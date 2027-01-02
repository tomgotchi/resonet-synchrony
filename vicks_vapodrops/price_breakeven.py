"""Most the candy itself can cost per piece before the pack loses money.
ASSUMPTIONS, not P&G data: 12% VAT, 20% store margin, 10% distributor margin,
20% of income on marketing, P4 pack and P1 shipping for 10 pieces."""
def received(price): return price / 1.12 * .8 * .9
def limit(price, n, pack=4, ship=1): return (received(price) * .8 - pack - ship) / n
if __name__ == "__main__":
    for price, n, pack, ship in [(35, 10, 4, 1), (25, 10, 4, 1), (20, 10, 4, 1), (15, 4, 2.4, .4)]:
        print(f"P{price} for {n}: maker receives P{received(price):.2f}; break-even P{limit(price, n, pack, ship):.2f} a piece")
    print(f"Maxx at P0.86 a piece: maker receives P{received(.86):.2f}")
