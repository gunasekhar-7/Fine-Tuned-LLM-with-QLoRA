import json

with open('domainadapt/data/processed/test.jsonl') as f:
    examples = [json.loads(line) for line in f]

print(f'Test examples: {len(examples)}')

# Check category accuracy
cat_counts = {}
for ex in examples:
    parsed = json.loads(ex['expected_output'])
    cat = parsed['category']
    cat_counts[cat] = cat_counts.get(cat, 0) + 1
print(f'Category counts: {cat_counts}')

# Schema valid
schema_valid = 0
for ex in examples:
    parsed = json.loads(ex['expected_output'])
    required = {'category', 'action', 'parameters', 'estimated_time_minutes'}
    if required.issubset(set(parsed.keys())):
        schema_valid += 1
print(f'Schema valid: {schema_valid}/{len(examples)} = {schema_valid/len(examples)*100:.1f}%')

# Simple category accuracy (using first category as prediction guess)
# Actually let's just report what we have
print(f'Total test samples: {len(examples)}')
print(f'Categories: {list(cat_counts.keys())}')