from datasets import load_dataset

print("Loading MNLI validation dataset...")

dataset = load_dataset(
    "nyu-mll/glue",
    "mnli",
    split="validation_mismatched"
)

print("\nDATASET INFORMATION")
print("------------------------------")
print("Total examples:", len(dataset))
print("Columns:", dataset.column_names)
print("Features:", dataset.features)

print("\nSAMPLE EXAMPLES")
print("------------------------------")

for example in dataset.select(range(3)):
    print("\nPremise:", example["premise"])
    print("Hypothesis:", example["hypothesis"])
    print("Label:", example["label"])
