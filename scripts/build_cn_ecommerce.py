"""Build the synthetic Chinese ecommerce SQLite demo from a fixed seed."""

import argparse
import os
import random
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DB_ID = "cn_ecommerce"
FIRST = date(2026, 7, 1)
LAST = date(2026, 10, 31)
CHANNELS = ("自营商城", "直播", "小程序")
REGIONS = (("湖北", "华中"), ("广东", "华南"), ("浙江", "华东"), ("四川", "西南"), ("北京", "华北"))
CATEGORIES = ("食品", "家居", "数码", "美妆", "运动")
PAID = ("paid", "shipped", "completed")
SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE users (
    user_id INTEGER PRIMARY KEY, register_time TEXT NOT NULL, province TEXT NOT NULL,
    region TEXT NOT NULL, is_internal_test INTEGER NOT NULL
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY, product_name TEXT NOT NULL, category TEXT NOT NULL,
    list_price INTEGER NOT NULL, is_active INTEGER NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, channel TEXT NOT NULL,
    order_status TEXT NOT NULL, created_at TEXT NOT NULL, paid_at TEXT,
    goods_amount INTEGER NOT NULL, shipping_fee INTEGER NOT NULL, paid_amount INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (user_id)
);
CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL, product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL, unit_price INTEGER NOT NULL, item_amount INTEGER NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders (order_id),
    FOREIGN KEY (product_id) REFERENCES products (product_id)
);
CREATE TABLE refunds (
    refund_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL, refund_status TEXT NOT NULL,
    refund_amount INTEGER NOT NULL, refunded_at TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders (order_id)
);
"""

# Order ID is the row position, starting at 1. Monetary values are integer cents.
FIXED_ORDERS = (
    (1, "直播", "completed", date(2026, 9, 29), 12000, 800),
    (2, "自营商城", "completed", date(2026, 9, 24), 8500, 500),
    (3, "小程序", "completed", date(2026, 9, 8), 18000, 600),
    (4, "直播", "completed", date(2026, 9, 12), 8000, 0),
    (300, "直播", "completed", date(2026, 10, 7), 999900, 100),
    (5, "小程序", "cancelled", date(2026, 10, 11), 5000, 400),
    (6, "小程序", "completed", date(2026, 8, 25), 10000, 600),
)
FIXED_REFUNDS = (
    (1, "approved", 3000, date(2026, 10, 3)),
    (2, "approved", 1500, date(2026, 10, 4)),
    (3, "approved", 1000, date(2026, 9, 14)),
    (3, "approved", 2500, date(2026, 9, 21)),
    (4, "rejected", 4000, date(2026, 9, 15)),
    (7, "approved", 1200, date(2026, 9, 2)),
)


def timestamp(day, hour):
    return f"{day.isoformat()}T{hour:02}:00:00+08:00"


def write_database(conn):
    rng = random.Random(2026)
    days = (LAST - FIRST).days
    registered = {user: FIRST if user <= 6 or user == 300 else FIRST + timedelta(days=rng.randrange(days + 1))
                  for user in range(1, 301)}
    prices = {product: rng.randrange(12, 280) * 100 - 10 for product in range(1, 41)}
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO users VALUES (?, ?, ?, ?, ?)", (
        (user, timestamp(day, 8), *rng.choice(REGIONS), int(user > 290))
        for user, day in registered.items()
    ))
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", (
        (product, f"{category}商品{product:02}", category, price, int(product % 8 != 0))
        for product, price in prices.items() for category in (CATEGORIES[(product - 1) % len(CATEGORIES)],)
    ))
    refunds = list(FIXED_REFUNDS)
    for order in range(1, 1001):
        if order <= len(FIXED_ORDERS):
            user, channel, status, day, unit_price, shipping = FIXED_ORDERS[order - 1]
            lines = [(order, 1, unit_price)]
        else:
            user = rng.choice(tuple(registered))
            day = registered[user] + timedelta(days=rng.randrange((LAST - registered[user]).days + 1))
            channel = rng.choice(CHANNELS)
            status = rng.choices(("pending_pay", "cancelled", *PAID), (8, 7, 10, 20, 55))[0]
            shipping = rng.choice((0, 500, 800, 1000))
            lines = [(product, rng.randint(1, 3), prices[product])
                     for product in rng.sample(range(1, 41), rng.randint(1, 4))]
        goods = sum(quantity * price for _, quantity, price in lines)
        paid_at = timestamp(day, 11) if status in PAID else None
        paid_amount = goods + shipping if paid_at else 0
        conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (order, user, channel, status, timestamp(day, 10), paid_at, goods, shipping, paid_amount))
        conn.executemany(
            """INSERT INTO order_items (order_id, product_id, quantity, unit_price, item_amount)
               VALUES (?, ?, ?, ?, ?)""",
            ((order, product, quantity, price, quantity * price) for product, quantity, price in lines),
        )
        if order > len(FIXED_ORDERS) and paid_at and day < LAST and rng.random() < 0.22:
            remaining = paid_amount
            for _ in range(rng.randint(1, 2)):
                refund_status = rng.choices(("approved", "rejected", "processing"), (7, 2, 1))[0]
                refund_day = day + timedelta(days=rng.randint(1, min(35, (LAST - day).days)))
                amount = rng.randint(1, min(remaining, paid_amount // 2))
                refunds.append((order, refund_status, amount, refund_day))
                if refund_status == "approved":
                    remaining -= amount
    conn.executemany(
        "INSERT INTO refunds (order_id, refund_status, refund_amount, refunded_at) VALUES (?, ?, ?, ?)",
        ((order, status, amount, timestamp(day, 12)) for order, status, amount, day in refunds),
    )


def build(data_dir):
    folder = Path(data_dir) / "databases" / DB_ID
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{DB_ID}.sqlite"
    with TemporaryDirectory(dir=folder) as directory:
        temporary = Path(directory) / path.name
        with closing(sqlite3.connect(temporary)) as conn, conn:
            write_database(conn)
        temporary.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("VSA_DATA_DIR") or ROOT / "data")
    print(build(parser.parse_args().data_dir))


if __name__ == "__main__":
    main()
