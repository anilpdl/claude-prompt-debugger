"""A fake order report, used only as test input."""

from utils import order_total


def main():
    orders = [{"customer": "Jane Doe", "email": "user@example.com", "items": [3, 4, 5]}]
    for order in orders:
        print(order["customer"], order_total(order))


if __name__ == "__main__":
    main()
