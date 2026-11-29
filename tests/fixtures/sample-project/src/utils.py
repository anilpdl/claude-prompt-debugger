"""Helpers for the fake order report."""


def order_total(order):
    return sum(order["items"])
