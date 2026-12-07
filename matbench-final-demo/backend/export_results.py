
import csv
import os

def export_benchmark_results(results, output_path):
    if not results:
        raise ValueError("No benchmark results available")

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True
    )

    fieldnames = list(results[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    return output_path
