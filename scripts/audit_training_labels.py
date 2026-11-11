"""Read-only, training-only lexical screen; labels are never inferred or changed."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    'segregation_candidates': r'separate.{0,60}(race|white|colored)|white.{0,60}colored|white persons|racial restrictions',
    'protective_language_candidates': r'prohibit.{0,35}discriminat|shall not discriminat|against discrimination|equal rights|protect.{0,35}(victim|discriminat)|combat.{0,25}discriminat',
    'sensitive_topic_candidates': r'School for the Deaf|School for the Blind|term disability|sexual abuse|sexual assault|immigration status',
    'explicit_separation_candidates': r'separate (?:and (?:apart|distinct) )?.{0,70}(white|colored|race)|(?:white|colored|races).{0,60}(?:kept separate|separate and apart)',
    'discrimination_prohibition_candidates': r'prohibit\w* discrimination|shall not discriminate',
    'school_name_candidates': r'School for the (?:Blind|Deaf)',
    'statutory_citation_candidates': r'^§\s*224[123]',
}
SELECTED = ['13219', '14391', '13590', '13273', '3490', '12331',
            '9539', '4567', '14862', '14329', '8175', '8524']


def main():
    source = ROOT / 'data/processed/train.csv'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = json.loads((ROOT / 'data/processed/manifest.json').read_text())
    assert digest == manifest['output_sha256']['train.csv']
    with source.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert all(row['split'] == 'train' for row in rows)
    assert len({row['sentence_id'] for row in rows}) == len(rows)
    result = {'input': 'data/processed/train.csv', 'sha256': digest,
              'n': len(rows), 'method': 'Case-insensitive regex screen; categories overlap. Matches are candidates, not adjudicated labels or error counts.',
              'categories': {}}
    for name, pattern in PATTERNS.items():
        matches = [row for row in rows if re.search(pattern, row['text'], re.I | re.S)]
        result['categories'][name] = {
            'pattern': pattern, 'n': len(matches),
            'labels': dict(Counter(row['bias_label'] for row in matches)),
            'augmentation': dict(Counter(row['is_augmented'] for row in matches)),
            'source_by_label': {source_name: dict(Counter(row['bias_label'] for row in matches if row['source'] == source_name))
                                for source_name in sorted({row['source'] for row in matches})},
            'sentence_ids': [row['sentence_id'] for row in matches],
        }
    by_id = {row['sentence_id']: row for row in rows}
    result['selected_training_examples'] = [by_id[sid] for sid in SELECTED]
    output = ROOT / 'reports/training_label_audit.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    print(f'Audited {len(rows)} training examples; wrote {output}')


if __name__ == '__main__':
    main()
