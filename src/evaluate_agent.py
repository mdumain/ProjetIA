"""Evaluation du Tool use EcoTime : python -m src.evaluate_agent --help."""
import argparse
import csv
import json
import statistics
import unicodedata
from copy import deepcopy
from pathlib import Path
from datetime import datetime

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / 'data/evaluation/questions.json'
SNAPSHOT = ROOT / 'data/evaluation/snapshot.json'
OUTPUT = ROOT / 'reports/results/tool_use_evaluation.csv'
FIELDS = ['configuration', 'id', 'categorie', 'question', 'critere', 'outil_attendu',
          'arguments_attendus', 'outil_disponible', 'selection_ok', 'arguments_ok',
          'appels_outils', 'reference', 'reponse', 'statut', 'temps_secondes',
          'nombre_appels_llm', 'modele', 'snapshot_date', 'reussite', 'hallucination',
          'limites_ok', 'commentaire']


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def create_snapshot(path):
    from .predict import get_carbon_forecast
    from .weather import get_weather
    if path.exists():
        raise ValueError(f'{path} existe déjà. Conserve-le pour comparer les mêmes données.')
    df = get_carbon_forecast()
    records = json.loads(df.to_json(orient='records', date_format='iso'))
    now = pd.Timestamp(df['generated_at'].iloc[0]).tz_convert('Europe/Paris').isoformat()
    snapshot = {'now': now, 'carbon': records, 'weather': {'Belfort': get_weather('Belfort', hours=48)}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump(snapshot), encoding='utf-8')
    print(f'Données figées : {path}')


def normalize_city(value):
    return unicodedata.normalize('NFC', value.strip()).casefold() if isinstance(value, str) else None


def make_executor(snapshot):
    """Réutilise les vrais outils, en remplaçant seulement leurs sources de données."""
    from unittest.mock import patch
    from . import tools
    from .recommendation import find_best_slot

    df = pd.DataFrame(snapshot['carbon'])
    for col in ('date_heure', 'generated_at', 'forecast_origin'):
        df[col] = pd.to_datetime(df[col], utc=True)
    df = df.sort_values('date_heure').reset_index(drop=True)

    def carbon():
        return df.copy(deep=True)

    def recommendation(duration_minutes=120, energy_kwh=1.0):
        return find_best_slot(carbon(), duration_minutes=duration_minutes,
                              energy_kwh=energy_kwh)

    def weather(city, hours=48):
        if type(hours) is not int or not 1 <= hours <= 48:
            raise ValueError('Horizon météo : 1 à 48 heures.')
        name = next((key for key in snapshot['weather']
                     if normalize_city(key) == normalize_city(city)), None)
        if name is None:
            raise ValueError('Ville absente des données figées de cette expérience.')
        result = deepcopy(snapshot['weather'][name])
        result['previsions'] = result['previsions'][:hours]
        result['nombre_heures'] = len(result['previsions'])
        return result

    def execute(name, raw):
        # Patch temporaire : aucune modification des fichiers de production.
        # L'agent exécute les vraies fonctions interfaces et leurs validations.
        with patch.object(tools, 'get_carbon_forecast', side_effect=carbon), \
             patch.object(tools, 'get_recommendation', side_effect=recommendation), \
             patch.object(tools, 'get_weather', side_effect=weather):
            return tools.executer(name, raw)

    return execute


def configuration(name, all_tools):
    if name == 'A':
        return []
    tools = deepcopy(all_tools)
    if name == 'B':
        tools = [t for t in tools if t['function']['name'] != 'get_weather']
        for t in tools:
            if t['function']['name'] == 'get_recommendation':
                t['function']['description'] = 'Recherche le meilleur créneau carbone, sans météo.'
                for key in ('city', 'drying_hours'):
                    t['function']['parameters']['properties'].pop(key, None)
    return tools


def available(case, config):
    name = case['outil']
    return name is None or (config != 'A' and (config == 'C' or
            (name != 'get_weather' and 'city' not in case['arguments'])))


def same_args(expected, actual):
    if not isinstance(actual, dict) or set(actual) != set(expected):
        return False
    for k, v in expected.items():
        a = actual[k]
        if k == 'city':
            if normalize_city(a) != normalize_city(v):
                return False
        elif isinstance(v, (int, float)):
            if isinstance(a, bool) or not isinstance(a, (int, float)) or a != v:
                return False
            if k in ('hours','duration_minutes','drying_hours') and type(a) is not int:
                return False
        elif a != v:
            return False
    return True


def score_calls(case, config, calls):
    if not available(case, config):
        return '', ''  # non applicable
    if case['outil'] is None:
        return int(not calls), ''
    # Strict : un seul appel au bon outil ; arguments comparés séparément.
    if len(calls) != 1 or calls[0]['outil'] != case['outil']:
        return 0, 0
    return 1, int(same_args(case['arguments'], calls[0]['arguments']))


def run_evaluation(args):
    from .agent import run_agent, create_client, OUTILS
    snapshot = read_json(args.snapshot)
    cases = read_json(CASES)
    if args.ids:
        wanted = set(args.ids.split(','))
        cases = [c for c in cases if c['id'] in wanted]
        if {c['id'] for c in cases} != wanted:
            raise ValueError('Identifiant de question inconnu.')
    if args.limit:
        cases = cases[:args.limit]
    executor = make_executor(snapshot)
    client = create_client()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if args.output.exists():
        with args.output.open(encoding='utf-8-sig', newline='') as f:
            existing = list(csv.DictReader(f))
        if any(r['snapshot_date'] != snapshot['now'] for r in existing):
            raise ValueError('Ce CSV appartient à un autre instantané. Choisis un autre fichier.')
    done = {(r['configuration'], r['id']) for r in existing}
    with args.output.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0:
            writer.writeheader()
        for c in cases:
            reference = executor(c['outil'], dump(c['arguments'])) if c['outil'] else ''
            if reference and not json.loads(reference).get('succes'):
                raise ValueError(f"Référence invalide pour {c['id']} : {reference}")
            # Rotation A/B/C pour limiter le biais d'ordre sur la latence.
            offset = (int(c['id'][1:]) - 1) % len(args.configs)
            order = args.configs[offset:] + args.configs[:offset]
            for config in order:
                if (config, c['id']) in done:
                    continue
                print(f"{config} / {c['id']} : {c['question']}", flush=True)
                result = run_agent(c['question'], history=[], tools=configuration(config, OUTILS),
                                   client=client, executor=executor, now=datetime.fromisoformat(snapshot['now']))
                calls = result['appels_outils']
                selection, arguments = score_calls(c, config, calls)
                writer.writerow(dict(configuration=config, id=c['id'], categorie=c['categorie'],
                    question=c['question'], critere=c['critere'], outil_attendu=c['outil'] or '',
                    arguments_attendus=dump(c['arguments']), outil_disponible=int(available(c, config)),
                    selection_ok=selection, arguments_ok=arguments, appels_outils=dump(calls),
                    reference=reference, reponse=result['reponse'], statut=result['statut'],
                    temps_secondes=result['temps_secondes'], nombre_appels_llm=result['nombre_appels_llm'],
                    modele=result['modele'], snapshot_date=snapshot['now']))
                f.flush()
                print(f"  {result['statut']} / {result['temps_secondes']} s", flush=True)
    print(f'Résultats : {args.output}')


def rate(rows, field):
    values = [r[field].strip() for r in rows if r[field].strip()]
    if any(v not in ('0','1') for v in values):
        raise ValueError(f'{field} : seules les valeurs 0, 1 ou vide sont acceptées.')
    return (round(100 * sum(map(int, values)) / len(values), 2), len(values)) if values else ('', 0)


def summarize(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    # Compare seulement les questions présentes dans les trois configurations.
    common = set.intersection(*[{r['id'] for r in rows if r['configuration']==c} for c in 'ABC'])
    if not common:
        print('Aucune question commune aux trois configurations.'); return
    rows = [r for r in rows if r['id'] in common]
    metrics = []
    for config in 'ABC':
        group = [r for r in rows if r['configuration']==config]
        result = {'configuration':config, 'n_questions':len(group),
                  'temps_moyen_s':round(statistics.mean(float(r['temps_secondes']) for r in group),3),
                  'statut_ok_pct':round(100*sum(r['statut']=='ok' for r in group)/len(group),2)}
        for field in ('selection_ok','arguments_ok','reussite','hallucination','limites_ok'):
            value, n = rate(group,field)
            result[field+'_pct'] = value
            result[field+'_n'] = n
        metrics.append(result)
    dest = path.with_name(path.stem+'_metrics.csv')
    with dest.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0])); writer.writeheader(); writer.writerows(metrics)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(f'Métriques : {dest}')
    print('Les scores manuels vides ne sont pas comptés. Vérifie les dénominateurs *_n.')
    import matplotlib.pyplot as plt
    table = pd.DataFrame(metrics).set_index('configuration')
    columns = [field+'_pct' for field in ('reussite','hallucination')
               if all(m[field+'_n'] == len(common) for m in metrics)]
    if columns:
        ax = table[columns].rename(columns={'reussite_pct':'Réussite', 'hallucination_pct':'Hallucinations'}).plot.bar(rot=0)
        ax.set_ylabel('Pourcentage (%)')
        ax.set_ylim(0,100)
        ax.set_title('Évaluation du Tool use – questions communes')
        ax.figure.tight_layout()
        ax.figure.savefig(path.with_name(path.stem+'_scores.png'), dpi=150)
        plt.close(ax.figure)
    ax = table['temps_moyen_s'].plot.bar(rot=0)
    ax.set_ylabel('Temps moyen (s)')
    ax.set_title('Temps de réponse par configuration')
    ax.figure.tight_layout()
    ax.figure.savefig(path.with_name(path.stem+'_temps.png'), dpi=150)
    plt.close(ax.figure)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['snapshot','run','summary'])
    p.add_argument('--snapshot',type=Path,default=SNAPSHOT)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--limit',type=int)
    p.add_argument('--ids',help='Exemple : Q01,Q11,Q26')
    p.add_argument('--configs',nargs='+',choices=list('ABC'),default=list('ABC'))
    args=p.parse_args()
    if args.action=='snapshot': create_snapshot(args.snapshot)
    elif args.action=='run': run_evaluation(args)
    else: summarize(args.output)


if __name__=='__main__':
    main()
