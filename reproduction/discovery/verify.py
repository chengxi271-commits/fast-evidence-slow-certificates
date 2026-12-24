"""Record-level certificates for public Boolean query schemas."""

from dataclasses import dataclass, field
from typing import Any


def get_field(record: dict, path: str):
    value = record
    for key in path.split('.'):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def matches(record: dict, conditions: list[dict]) -> bool:
    for condition in conditions:
        value = get_field(record, condition['field'])
        expected = condition['value']
        op = condition.get('op', 'eq')
        if op == 'eq':
            passed = value == expected
        elif op == 'contains':
            passed = isinstance(value, str) and str(expected).casefold() in value.casefold()
        elif op == 'in':
            passed = value in expected
        elif op == 'ge':
            passed = value is not None and value >= expected
        elif op == 'le':
            passed = value is not None and value <= expected
        else:
            raise ValueError(f"Unsupported public predicate: {op}")
        if not passed:
            return False
    return True


@dataclass
class CertificateVerifier:
    schema: dict[str, Any]
    records: dict[str, dict]
    evidence: dict[str, set[str]] = field(default_factory=dict)
    proposed: int = 0
    accepted: int = 0
    rejected: int = 0

    def submit(self, atom: Any, visible_ids: set[str]) -> dict:
        """Recompute public predicates on source records, not model truth flags."""
        self.proposed += 1
        if not isinstance(atom, dict):
            return self._reject('malformed_atom')
        slot, rid = atom.get('slot'), atom.get('record_id')
        if not isinstance(slot, str) or slot not in self.schema['slots']:
            return self._reject('unknown_slot')
        if not isinstance(rid, str) or rid not in visible_ids or rid not in self.records:
            return self._reject('unavailable_source_record')
        record = self.records[rid]
        if not matches(record, self.schema.get('scope', [])):
            return self._reject('outside_query_scope')
        if not matches(record, self.schema['slots'][slot]['conditions']):
            return self._reject('predicate_false')
        is_new = rid not in self.evidence.setdefault(slot, set())
        self.evidence[slot].add(rid)
        self.accepted += 1
        return {'accepted': True, 'new_record': is_new, 'slot': slot, 'record_id': rid}

    def _reject(self, reason):
        self.rejected += 1
        return {'accepted': False, 'reason': reason}

    def complete(self) -> bool:
        return any(all(self.evidence.get(slot) for slot in clause) for clause in self.schema['any_of'])

    def certificate(self):
        for clause in self.schema['any_of']:
            if all(self.evidence.get(slot) for slot in clause):
                return {'query_id': self.schema['query_id'], 'rule_version': self.schema['rule_version'],
                        'premises': [{'slot': s, 'record_id': sorted(self.evidence[s])[0]} for s in clause]}
        return None

    def replay(self, certificate: dict) -> bool:
        if certificate.get('query_id') != self.schema['query_id']:
            return False
        if certificate.get('rule_version') != self.schema['rule_version']:
            return False
        verifier = CertificateVerifier(self.schema, self.records)
        premises = certificate.get('premises', [])
        if not isinstance(premises, list):
            return False
        for atom in premises:
            if not verifier.submit(atom, set(self.records))['accepted']:
                return False
        return verifier.complete()


def private_catalog(schema, records):
    """Evaluator-only matching records; never include this object in model requests."""
    return {slot: [rid for rid, record in records.items()
                   if matches(record, schema.get('scope', [])) and matches(record, spec['conditions'])]
            for slot, spec in schema['slots'].items()}
