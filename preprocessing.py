"""Преобразования для ноутбука и Streamlit (без обучения на новых данных)."""

import re

import numpy as np
import pandas as pd


def make_features(data, add_features=False, log_mileage=False, add_categories=False):
    data = data.copy()
    full_name = data["name"].str.strip().str.split()
    data["name"] = full_name.str[0].str.title()
    if add_categories:
        data["car_model"] = full_name.str[:2].str.join(" ").str.title()
        data["first_owner_dealer"] = (
            data["owner"].eq("First Owner")
            & data["seller_type"].isin(["Dealer", "Trustmark Dealer"])
        ).astype(int)
    if add_features:
        data["age_squared"] = (2020 - data["year"]) ** 2
        data["power_per_seat"] = data["max_power"] / data["seats"]
    if log_mileage:
        data["km_driven"] = np.log1p(data["km_driven"])
    return data


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().replace(",", "").strip()
    parts = re.split(r"@|\bat\b|/", text, maxsplit=1)
    torque_part = parts[0]
    rpm_part = parts[1] if len(parts) == 2 else ""
    match = re.search(r"\d+(?:\.\d+)?", torque_part)
    torque = float(match.group()) if match else np.nan
    if "kgm" in torque_part and "nm" not in torque_part:
        torque *= 9.80665
    elif "kgm" in rpm_part and "nm" not in torque_part:
        torque = torque * 9.80665 if torque < 100 else np.nan
    match = re.match(
        r"\s*(\d+(?:\.\d+)?)(?:\s*[-–~]\s*(\d+(?:\.\d+)?))?", rpm_part
    )
    rpm = float(match.group(2) or match.group(1)) if match else np.nan
    return torque, rpm


def prepare_input(data, artifact):
    """Принимает исходный CSV или очищенные признаки с полным name."""
    data = data.copy()
    if "max_torque_rpm" not in data.columns:
        parsed = data["torque"].apply(parse_torque)
        data[["torque", "max_torque_rpm"]] = pd.DataFrame(
            parsed.tolist(), index=data.index,
        )
    for column in ["mileage", "engine", "max_power"]:
        data[column] = pd.to_numeric(
            data[column].astype("string").str.extract(
                r"(\d+(?:\.\d+)?)", expand=False,
            ), errors="coerce",
        ).astype(float)
    medians = artifact["train_medians"]
    for column in medians.index:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(medians[column])
    data[["engine", "seats"]] = data[["engine", "seats"]].astype(int)
    if (data["seats"] <= 0).any() or (data["km_driven"] < 0).any():
        raise ValueError("Число мест должно быть положительным, пробег — неотрицательным.")
    return data[artifact["input_columns"]]
