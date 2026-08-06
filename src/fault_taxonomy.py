import re

_TYPO_FIXES = {
    "dedesbalanceado": "desbalanceado",
    "ddesbalanceado": "desbalanceado",
    "desabalanceado": "desbalanceado",
    "desabanceado": "desbalanceado",
    "desbanlanceado": "desbalanceado",
    "mortor": "motor",
    "cockecocked": "cocked",
    "normla": "normal",
    "tes": "teste",
}

_OPERATIONAL_ROOTS = ["motor_desligado", "acelerando", "baseline", "teste", "normal"]

_FAULT_ROOTS = [
    "rolamento_combination", "rolamento_comb", "rolamento_inner", "rolamento_outer", "rolamento_ball",
    "desbalanceamento", "desbalanceado",
    "desalinhado",
    "cocked_rotor", "cocked",
    "correia",
    "polia",
    "eccentric_rotor", "eccentric",
    "ventoinha",
    "falta_fase",
]

_ALIAS = {
    "rolamento_comb": "rolamento_combination",
    "eccentric": "eccentric_rotor",
    "cocked": "cocked_rotor",
    "desbalanceamento": "desbalanceado",
}

DOCUMENTED_FAULT_FAMILIES = {
    "rolamento_inner", "rolamento_outer", "rolamento_ball", "rolamento_combination",
    "desbalanceado", "desalinhado", "cocked_rotor", "correia", "polia",
}

UNDOCUMENTED_FAULT_FAMILIES = {"eccentric_rotor", "ventoinha", "falta_fase"}

def clean_label(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"^new_", "", s)
    tokens = [ _TYPO_FIXES.get(tok, tok) for tok in s.split("_") ]
    return "_".join(tokens)

def classify_fault(raw: str) -> dict:
    cleaned = clean_label(raw)

    for root in _OPERATIONAL_ROOTS:
        if cleaned.startswith(root):
            return {"raw": raw, "category": "estado_operacional", "family": root, "documented": None}

    for root in _FAULT_ROOTS:
        if cleaned.startswith(root):
            family = _ALIAS.get(root, root)
            return {"raw": raw, "category": "falha", "family": family,
                     "documented": family in DOCUMENTED_FAULT_FAMILIES}

    return {"raw": raw, "category": "NAO_MAPEADO", "family": None, "documented": None}
