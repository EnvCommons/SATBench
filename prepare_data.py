"""Download SATBench dataset from HuggingFace and save as parquet."""

from datasets import load_dataset


def main():
    print("Downloading SATBench dataset from HuggingFace...")
    ds = load_dataset("LLM4Code/SATBench", split="train")
    print(f"Downloaded {len(ds)} records")

    output_path = "satbench.parquet"
    ds.to_parquet(output_path)
    print(f"Saved to {output_path}")

    # Print sample record fields
    sample = ds[0]
    print(f"\nFields: {list(sample.keys())}")
    print(f"dims: {sample['dims']}")
    print(f"num_vars: {sample['num_vars']}")
    print(f"num_clauses: {sample['num_clauses']}")
    print(f"satisfiable: {sample['satisfiable']}")
    print(f"conditions count: {len(sample['conditions'])}")


if __name__ == "__main__":
    main()
