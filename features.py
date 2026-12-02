import re

import numpy as np
import pandas as pd

RAW = ["name", "year", "km_driven", "fuel", "seller_type", "transmission",
       "owner", "mileage", "engine", "max_power", "torque", "seats"]
CATEGORIES = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]


def parse_torque(value):
    text = str(value).lower().replace(",", "").replace(" ", "")
    parts = re.split(r"@(?=\d)|at(?=\d)|/(?=\d)", text, maxsplit=1)
    amount = re.match(r"\d+(?:\.\d+)?", parts[0])
    if not amount:
        return np.nan, np.nan
    nm = float(amount[0])
    if "kgm" in text and "nm" not in text:
        nm *= 9.80665
    rpm = np.nan
    if len(parts) == 2:
        numbers = re.match(r"(\d+)(?:[-~](\d+)|\+/-([0-9]+))?", parts[1])
        if numbers:
            rpm = int(numbers[1]) + int(numbers[3] or 0)
            if numbers[2]:
                rpm = int(numbers[2])
    return nm, rpm


def clean(frame):
    df = frame.copy()
    for col in ("mileage", "engine", "max_power"):
        df[col] = df[col].astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False).astype(float)
    df[["torque", "max_torque_rpm"]] = pd.DataFrame(
        df["torque"].map(parse_torque).tolist(), index=df.index
    )
    return df


def car_features(frame, extra=False):
    df = clean(frame[RAW])
    words = df["name"].str.lower().str.split()
    if extra:
        df["model"] = words.str[:2].str.join(" ")
        df["power_per_litre"] = 1000 * df["max_power"] / df["engine"].replace(0, np.nan)
        df["year_squared"] = (df["year"] - 2000) ** 2
    df["name"] = words.str[0]
    return df
