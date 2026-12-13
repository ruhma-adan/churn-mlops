
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GX_ANALYTICS_ENABLED", "False")

import great_expectations as gx
import great_expectations.expectations as gxe
import pandas as pd
import yaml


CONTRACT = Path("contracts/churn_contract.yaml")


def load_contract(path=CONTRACT):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_expectations(contract):
    expectations = []
    columns = contract["columns"]

    # Check that the dataset contains exactly the expected columns
    expectations.append(
        gxe.ExpectTableColumnsToMatchSet(
            column_set=list(columns.keys()),
            exact_match=True
        )
    )

    for column, rules in columns.items():

        # Check column data type
        expected_types = {
            "int": "int64",
            "float": "float64",
            "str": "object"
        }

        if "type" in rules:
            expectations.append(
                gxe.ExpectColumnValuesToBeOfType(
                    column=column,
                    type_=expected_types[rules["type"]]
                )
            )

        # Check null values
        if rules.get("nullable") is False:
            expectations.append(
                gxe.ExpectColumnValuesToNotBeNull(column=column)
            )

        # Check uniqueness
        if rules.get("unique") is True:
            expectations.append(
                gxe.ExpectColumnValuesToBeUnique(column=column)
            )

        # Check allowed values
        if "allowed" in rules:
            expectations.append(
                gxe.ExpectColumnValuesToBeInSet(
                    column=column,
                    value_set=rules["allowed"]
                )
            )

        # Check minimum and maximum values
        if "min" in rules or "max" in rules:
            expectations.append(
                gxe.ExpectColumnValuesToBeBetween(
                    column=column,
                    min_value=rules.get("min"),
                    max_value=rules.get("max")
                )
            )

    return expectations


def validate_dataframe(df, contract_path=CONTRACT):
    contract = load_contract(contract_path)

    context = gx.get_context(mode="ephemeral")

    datasource = context.data_sources.add_pandas(
        name="churn_datasource"
    )

    asset = datasource.add_dataframe_asset(
        name="churn_dataframe"
    )

    batch_definition = asset.add_batch_definition_whole_dataframe(
        "churn_batch"
    )

    batch = batch_definition.get_batch(
        batch_parameters={"dataframe": df}
    )

    suite = gx.ExpectationSuite(
        name="churn_contract_suite"
    )

    expectations = build_expectations(contract)

    for expectation in expectations:
        suite.add_expectation(expectation)

    validation_result = batch.validate(suite)

    result_data = validation_result.to_json_dict()

    failures = []

    for check in result_data.get("results", []):
        if not check.get("success", False):
            config = check.get("expectation_config", {})
            result = check.get("result", {})
            kwargs = config.get("kwargs", {})

            failures.append({
                "column": kwargs.get("column", "table"),
                "expectation": config.get("type", "unknown"),
                "unexpected_count": result.get("unexpected_count", 0)
            })

    return {
        "contract": contract["name"],
        "version": contract["version"],
        "rows": len(df),
        "checks": len(expectations),
        "success": validation_result.success,
        "failures": failures
    }


def main():
    csv_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("data/raw/churn.csv")
    )

    if not csv_path.exists():
        print(f"Dataset not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)

    report = validate_dataframe(df)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "validation.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    if report["success"]:
        print(
            f"Data contract PASSED: "
            f"{report['checks']} checks on {report['rows']} rows"
        )
    else:
        print("Data contract FAILED")

        for failure in report["failures"]:
            print(
                f"Column: {failure['column']} | "
                f"Check: {failure['expectation']} | "
                f"Unexpected values: {failure['unexpected_count']}"
            )

    print(f"Report saved: {report_path}")

    sys.exit(0 if report["success"] else 1)


if __name__ == "__main__":
    main()
