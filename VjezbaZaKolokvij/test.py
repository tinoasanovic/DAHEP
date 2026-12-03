import random


def nasumican_broj(minimum=0, maksimum=100):
    """Vraća nasumičan cijeli broj između minimum i maksimum (uključivo)."""
    return random.randint(minimum, maksimum)


if __name__ == "__main__":
    print(nasumican_broj())
