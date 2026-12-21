"""Детерминированная имитация двух периодов без дублирования заявок."""

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from common import DATA, SEED


def split(df):
    reference = (
        df.groupby("bad", group_keys=False)
        .apply(lambda g: g.sample(n={0: 340, 1: 60}[g.name], random_state=SEED))
        .sample(frac=1, random_state=SEED)
    )
    now = df.drop(reference.index).copy()
    now["age"] += 5
    train, test = train_test_split(
        now, test_size=300, stratify=now.bad, random_state=SEED
    )
    current, valid = train_test_split(
        train, test_size=100, stratify=train.bad, random_state=SEED
    )
    return {"reference": reference, "current": current, "validation": valid, "ab": test}


if __name__ == "__main__":
    df = fetch_openml("credit-g", version=1, as_frame=True).frame.copy()
    df["bad"] = (df.pop("class") == "bad").astype(int)
    for name, part in split(df).items():
        part.to_csv(DATA / f"{name}.csv", index_label="row_id")
        print(name, len(part), "bad", part.bad.mean(), "mean age", part.age.mean())
