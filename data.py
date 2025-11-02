# ✅ Final Working Code for Synthetic Placement Dataset Generation (700 rows, 50/50 balance)

import random
import pandas as pd
import numpy as np

# Set seeds for reproducibility
random.seed(42)
np.random.seed(42)

TOTAL = 700
TARGET_PLACED = TOTAL // 2  # aim for ~50% placed
tiers = ['tier1', 'tier2', 'tier3']

# Tier quotas (roughly equal)
tier_quota = [TOTAL // 3, TOTAL // 3, TOTAL - 2*(TOTAL // 3)]

rows = []
placed_count = 0

def make_row_for_label(tier, want_placed):
    """Generate a single student row according to placement rules."""
    def cgpa_in_range(low, high):
        return round(random.uniform(low, high), 2)

    cgpa = round(random.uniform(4.0, 10.0), 2)
    internship = random.choice(['Yes','No'])
    certifications = random.randint(0, 12)
    backlogs = random.randint(0, 4)
    projects = random.randint(0, 8)

    if tier == 'tier1':
        if want_placed:
            cgpa = cgpa_in_range(6.0, 10.0)
            backlogs = random.choice([0,1,2])
        else:
            if random.random() < 0.5:
                cgpa = cgpa_in_range(4.0, 5.99)
            else:
                backlogs = random.randint(3, 5)

    elif tier == 'tier2':
        if want_placed:
            cgpa = cgpa_in_range(7.0, 10.0)
            certifications = random.randint(5, 12)
            projects = random.randint(3, 8)
            backlogs = random.choice([0,1])
        else:
            violation = random.choice(['cgpa','certs','projects','backlogs'])
            if violation == 'cgpa':
                cgpa = cgpa_in_range(4.0, 6.99)
            elif violation == 'certs':
                certifications = random.randint(0, 4)
            elif violation == 'projects':
                projects = random.randint(0, 2)
            else:
                backlogs = random.randint(2, 4)

    elif tier == 'tier3':
        if want_placed:
            cgpa = cgpa_in_range(7.5, 10.0)
            internship = 'Yes'
            projects = random.randint(6, 10)
            certifications = random.randint(7, 12)
            backlogs = 0
        else:
            violation = random.choice(['cgpa','internship','projects','certifications','backlogs'])
            if violation == 'cgpa':
                cgpa = cgpa_in_range(4.0, 7.49)
            elif violation == 'internship':
                internship = 'No'
            elif violation == 'projects':
                projects = random.randint(0, 5)
            elif violation == 'certifications':
                certifications = random.randint(0, 6)
            else:
                backlogs = random.randint(1, 3)

    # Determine placement result deterministically
    if tier == 'tier1':
        placed = 'Yes' if (cgpa >= 6.0 and backlogs < 3) else 'No'
    elif tier == 'tier2':
        placed = 'Yes' if (cgpa >= 7.0 and certifications >= 5 and projects >= 3 and backlogs <= 1) else 'No'
    else:
        placed = 'Yes' if (cgpa >= 7.5 and internship == 'Yes' and projects > 5 and certifications >= 7 and backlogs == 0) else 'No'

    if want_placed and placed != 'Yes':
        return None
    if (not want_placed) and placed != 'No':
        return None

    return {
        'college_tier': tier,
        'cgpa': cgpa,
        'internship': internship,
        'num_certifications': certifications,
        'num_backlogs': backlogs,
        'num_projects': projects,
        'placed': placed
    }

# Generate rows
for idx, tier in enumerate(tiers):
    quota = tier_quota[idx]
    generated = 0
    while generated < quota:
        remaining_rows_total = TOTAL - len(rows)
        remaining_placed_needed = TARGET_PLACED - placed_count
        prob_place = max(0.0, min(1.0, remaining_placed_needed / remaining_rows_total))
        want_placed = random.random() < prob_place
        attempt = make_row_for_label(tier, want_placed)
        tries = 0
        while attempt is None and tries < 10:
            attempt = make_row_for_label(tier, want_placed)
            tries += 1
        if attempt is None:
            want_placed = not want_placed
            attempt = make_row_for_label(tier, want_placed)
            if attempt is None:
                continue
        rows.append(attempt)
        generated += 1
        if attempt['placed'] == 'Yes':
            placed_count += 1

# Create DataFrame
df = pd.DataFrame(rows)

# Final diagnostics
summary = df.groupby(['college_tier','placed']).size().unstack(fill_value=0)

# Save dataset
out_path = 'final.csv'
df.to_csv(out_path, index=False)

# Print summary
print("✅ Saved CSV to:", out_path)
print("\nDataset shape:", df.shape)
print("\nPlacement counts by tier:\n", summary)
print("\nOverall placed count:", (df['placed'] == 'Yes').sum(), " / ", TOTAL)
print("\nSample rows:")
print(df.head(12))

print("\nFinal dataset saved as:", out_path)
