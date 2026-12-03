from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent
df = pd.read_csv(HERE / "data" / "fulldataset.csv")
print("Start:", df.shape)

# ============================================================
# 1. Rename the four unnamed columns (from the NIJ codebook)
# ============================================================
df = df.rename(columns={
    "_v1": "Prior_Arrest_Episodes_PPViolationCharges",
    "_v2": "Prior_Conviction_Episodes_PPViolationCharges",
    "_v3": "Prior_Conviction_Episodes_DomesticViolenceCharges",
    "_v4": "Prior_Conviction_Episodes_GunCharges",
})

# ============================================================
# 2. Column lists (short names as in the file)
# ============================================================
count_cols = [
    "Dependents",
    "Prior_Arrest_Episodes_Felony", "Prior_Arrest_Episodes_Misd",
    "Prior_Arrest_Episodes_Violent", "Prior_Arrest_Episodes_Property",
    "Prior_Arrest_Episodes_Drug", "Prior_Arrest_Episodes_PPViolationCharges",
    "Prior_Conviction_Episodes_Felony", "Prior_Conviction_Episodes_Misd",
    "Prior_Conviction_Episodes_Prop", "Prior_Conviction_Episodes_Drug",
    "Delinquency_Reports", "Program_Attendances",
    "Program_UnexcusedAbsences", "Residence_Changes",
]

binary_cols = [
    "Gang_Affiliated",
    "Prior_Arrest_Episodes_DVCharges", "Prior_Arrest_Episodes_GunCharges",
    "Prior_Conviction_Episodes_Viol", "Prior_Conviction_Episodes_PPViolationCharges",
    "Prior_Conviction_Episodes_DomesticViolenceCharges", "Prior_Conviction_Episodes_GunCharges",
    "Prior_Revocations_Parole", "Prior_Revocations_Probation",
    "Condition_MH_SA", "Condition_Cog_Ed", "Condition_Other",
    "Violations_ElectronicMonitoring", "Violations_Instruction",
    "Violations_FailToReport", "Violations_MoveWithoutPermission",
    "Employment_Exempt",
]

ordinal_maps = {
    "Age_at_Release": {"18-22": 1, "23-27": 2, "28-32": 3, "33-37": 4,
                       "38-42": 5, "43-47": 6, "48 or older": 7},
    "Education_Level": {"Less than HS diploma": 1, "High School Diploma": 2,
                        "At least some college": 3},
    "Prison_Years": {"Less than 1 year": 1, "1-2 years": 2,
                     "Greater than 2 to 3 years": 3, "More than 3 years": 4},
}

# ============================================================
# 3. Name check — stop early if any name is wrong
# ============================================================
needed = count_cols + binary_cols + list(ordinal_maps.keys())
missing = [c for c in needed if c not in df.columns]
if missing:
    print("\nThese names are NOT in the file:", missing)
    print("\nAll columns in the file:")
    for c in df.columns:
        print("  ", c)
    raise SystemExit("Fix the names above, then run again.")

# ============================================================
# 4. Helper: turn Yes/No or True/False text into 1/0
# ============================================================
def to01(s):
    return s.astype(str).str.strip().str.lower().map(
        {"true": 1, "false": 0, "yes": 1, "no": 0, "1": 1, "0": 0}
    )

# ============================================================
# 5. Target and sample filters
# ============================================================
for col in ["Recidivism_Arrest_Year1", "Recidivism_Arrest_Year2"]:
    df[col] = to01(df[col])

df = df[df["Recidivism_Arrest_Year1"] == 0].copy()   # remove Year-1 arrestees
print("After Year-1 filter:", df.shape)

df = df[df["Jobs_Per_Year"].notna()].copy()           # remove the 808 parolees without an employment record
print("After removing parolees without an employment record:", df.shape)

# ============================================================
# 6. Count columns stored as text ("5 or more") -> number
#    Top-coded: "5 or more" becomes 5 (limitation)
# ============================================================
for col in count_cols:
    df[col] = df[col].astype(str).str.extract(r"(\d+)")[0].astype(float)

# ============================================================
# 7. Yes/No columns -> 1/0 (real missing stays missing)
# ============================================================
for col in binary_cols:
    missing_before = df[col].isna()
    df[col] = to01(df[col])
    df.loc[missing_before, col] = pd.NA

# ============================================================
# 8. Gang recode: missing only for women -> 0 (assumption)
# ============================================================
gang_missing = df["Gang_Affiliated"].isna()
print("\nGang missing — gender counts:\n", df.loc[gang_missing, "Gender"].value_counts())
df.loc[gang_missing & (df["Gender"] == "F"), "Gang_Affiliated"] = 0

# ============================================================
# 9. Ordinal columns -> ordered numbers
# ============================================================
for col, mapping in ordinal_maps.items():
    df[col] = df[col].map(mapping)

# ============================================================
# 10. PUMA is a region label, not a number
# ============================================================
df["Residence_PUMA"] = df["Residence_PUMA"].astype(str)

# ============================================================
# 11. Drop columns that are not features
# ============================================================
df = df.drop(columns=["ID", "Training_Sample", "Recidivism_Within_3years",
                      "Recidivism_Arrest_Year1", "Recidivism_Arrest_Year3"])

# ============================================================
# 12. Checks
# ============================================================
print("\n===== CHECKS =====")
print("Final shape:", df.shape)                                   # expect 17,303 rows
print(f"Base rate: {df['Recidivism_Arrest_Year2'].mean():.2%}")   # expect 26.39%
print("\nMissing values left (should only be drug tests, Avg_Days,")
print("Prison_Offense, Supervision_Level_First, Supervision_Risk_Score_First):")
print(df.isna().sum()[df.isna().sum() > 0])
print("\nText columns left (should be Gender, Race, Residence_PUMA,")
print("Prison_Offense, Supervision_Level_First):")
print(df.select_dtypes(include="object").columns.tolist())

# ============================================================
# 13. Save
# ============================================================
df.to_csv(HERE / "data" / "cleaned_year2.csv", index=False)
print("Saved: data/cleaned_year2.csv")