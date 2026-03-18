"""Calculator tool — simple arithmetic for LLM tool-calling demos."""

from langchain_core.tools import tool

_OPERATIONS = ("add", "subtract", "multiply", "divide")


@tool
def calculator(a: float, b: float, operation: str = "add") -> str:
    """Perform arithmetic on two numbers.

    Parameters
    ----------
    a:
        First operand.
    b:
        Second operand.
    operation:
        One of ``add``, ``subtract``, ``multiply``, ``divide``.
        Defaults to ``add``.

    Returns
    -------
    str
        The numeric result as a string, or an error message for unknown
        operations or division by zero.
    """
    if operation not in _OPERATIONS:
        return (
            f"Unknown operation '{operation}'. "
            f"Supported operations: {', '.join(_OPERATIONS)}."
        )

    if operation == "divide":
        if b == 0:
            return "Error: division by zero."
        result = a / b
    elif operation == "add":
        result = a + b
    elif operation == "subtract":
        result = a - b
    else:  # multiply
        result = a * b

    # Return a clean number string (drop trailing .0 for whole numbers).
    return str(int(result) if result == int(result) else result)
