"""Table 3 of the paper as printed: series -> column of :func:`src.inference.filter_table`.

``at_most`` marks a printed upper bound.
"""


def _row(*values: str | None) -> dict[str, tuple[str, str]]:
    columns = (
        "mean_lr2", "excess", "share_removed", "reject_5pct", "reject_1pct",
        "pooled_z", "paired_t", "wilcoxon_p",
    )
    kinds = {"wilcoxon_p": "at_most"}
    return {
        column: (value, kinds.get(column, "value"))
        for column, value in zip(columns, values, strict=True)
        if value is not None
    }


TABLE3_PAPER = {
    "raw": _row("0.4505", "0.0910", None, "88", "79", "44.1", None, None),
    "GARCH-normal": _row("0.4277", "0.0681", "0.25", "79", "61", "33.1", "5.7", "0.0001"),
    "GJR-t": _row("0.4224", "0.0629", "0.31", "73", "56", "30.1", "6.2", "0.0001"),
    "EWMA": _row("0.4345", "0.0749", "0.18", "81", "69", "36.3", "4.3", "0.0001"),
    "Rolling 21-day": _row("0.4401", "0.0806", "0.11", "85", "72", "38.9", "2.1", None),
}
# Wilcoxon p-value of the rolling filter, printed as a value rather than a bound.
TABLE3_PAPER["Rolling 21-day"]["wilcoxon_p"] = ("0.15", "value")
