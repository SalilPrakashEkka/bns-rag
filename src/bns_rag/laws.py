"""The three laws this project covers, and facts we validate the parser against."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Law:
    code: str  # BNS, BNSS, BSA
    name: str
    replaces: str
    old_code: str  # how people cite the law it replaced
    file: str  # PDF in data/raw/
    sections: int  # how many sections the Act has: the parser must find exactly these


LAWS: dict[str, Law] = {
    law.code: law
    for law in (
        Law(
            "BNS", "Bharatiya Nyaya Sanhita, 2023", "Indian Penal Code, 1860", "IPC", "bns.pdf", 358
        ),
        Law(
            "BNSS",
            "Bharatiya Nagarik Suraksha Sanhita, 2023",
            "Code of Criminal Procedure, 1973",
            "CrPC",
            "bnss.pdf",
            531,
        ),
        Law(
            "BSA",
            "Bharatiya Sakshya Adhiniyam, 2023",
            "Indian Evidence Act, 1872",
            "IEA",
            "bsa.pdf",
            170,
        ),
    )
}
