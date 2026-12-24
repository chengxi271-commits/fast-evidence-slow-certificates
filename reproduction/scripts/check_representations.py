"""Exhaustive small signed-report controls using the actual record verifier."""
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from discovery.verify import CertificateVerifier


def run():
    # The certificate proves that both reports exist, not that either report is true.
    schema = {'query_id': 'signed_reports', 'rule_version': 'report-v1',
              'scope': [{'field': 'claim', 'value': 'x'}],
              'slots': {s: {'conditions': [{'field': 'polarity', 'value': s}]} for s in ['support', 'refute']},
              'any_of': [['support', 'refute']]}
    records = {'a': {'claim': 'x', 'polarity': 'support'},
               'b': {'claim': 'x', 'polarity': 'refute'}}
    alphabet = [{'slot': 'support', 'record_id': 'a'}, {'slot': 'refute', 'record_id': 'b'},
                {'slot': 'refute', 'record_id': 'a'}, {'slot': 'support', 'record_id': 'missing'}, None]
    states, traces, prefixes = {0}, 0, 0
    for length in range(5):
        for trace in product(alphabet, repeat=length):
            verifier = CertificateVerifier(schema, records)
            accepted_list = []
            traces += 1
            for proposal in trace:
                decision = verifier.submit(proposal, set(records))
                if decision['accepted']:
                    accepted_list.append((decision['slot'], decision['record_id']))
                accepted_set = set(accepted_list)
                checkpoint = set(sorted(accepted_set))
                slots = {s for s, _ in accepted_set}
                projection = int('support' in slots) + 2*int('refute' in slots)
                states.add(projection)
                readouts = [all(any(s == slot for s, _ in representation) for slot in ['support', 'refute'])
                            for representation in [accepted_list, accepted_set, checkpoint]]
                readouts.append(projection == 3)
                if len(set(readouts + [verifier.complete()])) != 1:
                    raise AssertionError('Representations disagree under the common readout')
                prefixes += 1
    if states != {0, 1, 2, 3}:
        raise AssertionError('Four-valued state coverage is incomplete')
    load_controls = []
    for invalid_count in [0, 1, 8, 64]:
        verifier = CertificateVerifier(schema, records)
        verifier.submit(alphabet[0], {'a'})
        for index in range(invalid_count):
            verifier.submit(alphabet[2 + index % 3], set(records))
        verifier.submit(alphabet[1], {'b'})
        assert verifier.replay(verifier.certificate()) and verifier.rejected == invalid_count
        load_controls.append({'invalid_submissions': invalid_count, 'valid_records_retained': 2,
                              'certificate_replay': True})
    return {'kind': 'constructed_signed_report_representation_and_verifier_controls',
            'traces': traces, 'checked_prefixes': prefixes, 'four_value_states': sorted(states),
            'readouts': ['verified_list', 'verified_set', 'positive_negative_projection', 'full_checkpoint'],
            'all_prefix_readouts_equal': True, 'invalid_load_controls': load_controls,
            'scope': 'The readout asks whether opposing source reports both exist; no world-truth, '
                     'distributed-consensus or denial-of-service performance claim is tested.'}


if __name__ == '__main__':
    result = run()
    out = ROOT / 'results/representation_controls.json'
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
