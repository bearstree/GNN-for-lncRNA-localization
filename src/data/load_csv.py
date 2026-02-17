import pandas as pd

ID_COL = "transcript_id"
SEQ_COL = "sequence"

def list_cell_lines(df: pd.DataFrame):
    exclude = {ID_COL, SEQ_COL}
    return [c for c in df.columns if c not in exclude]

def make_subset(df: pd.DataFrame, cell_line: str):
    sub = df[[ID_COL, SEQ_COL, cell_line]].dropna(subset=[cell_line]).copy()
    sub["Class"] = (sub[cell_line] >= 0).astype(int)
    return sub[[ID_COL, SEQ_COL, cell_line, "Class"]].rename(columns={cell_line:"cell_value"})
