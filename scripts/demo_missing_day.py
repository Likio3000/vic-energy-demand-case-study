"""Show next-calendar-day demand targets for the bundled synthetic daily readings."""
import csv
from datetime import date, timedelta
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "synthetic_daily_demand.csv"


def main():
    with FIXTURE.open(newline="", encoding="utf-8") as source:
        demand = {
            date.fromisoformat(row["date"]): int(row["demand_mwh"])
            for row in csv.DictReader(source)
        }

    print("Synthetic daily demand (MWh)")
    print("date        observed  next day")
    last_day = max(demand)
    for day, observed in sorted(demand.items()):
        tomorrow = day + timedelta(days=1)
        if tomorrow in demand:
            label = str(demand[tomorrow])
        elif tomorrow > last_day:
            label = "unavailable (end of sample)"
        else:
            label = "unavailable (missing day)"
        print(f"{day}  {observed:>8}  {label}")


if __name__ == "__main__":
    main()
