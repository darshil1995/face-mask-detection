"""
exception.py
------------
Custom exception class that enriches Python's built-in exceptions with the
exact file name and line number where the error originated.
"""

import sys


def error_message_detail(error: Exception, error_detail: sys) -> str:
    """
    Build a human-readable error string with file path and line number.

    Parameters
    ----------
    error        : The caught exception object.
    error_detail : The `sys` module (passed so we can call sys.exc_info()).
    """
    _, _, exc_tb = error_detail.exc_info()

    # ✅ FIX: exc_tb can be None when raised outside an except block
    if exc_tb is None:
        return f"Error: {str(error)} (traceback unavailable)"

    file_name = exc_tb.tb_frame.f_code.co_filename
    line_no   = exc_tb.tb_lineno
    return f"Error in [{file_name}] at line [{line_no}]: {str(error)}"


class CustomException(Exception):
    """
    Wraps any exception with a richer message containing location information.

    Usage
    -----
    try:
        risky_operation()
    except Exception as e:
        raise CustomException(e, sys) from e   # ✅ `from e` preserves the chain
    """

    def __init__(self, error_message: Exception, error_detail: sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail)

    def __str__(self) -> str:
        return self.error_message
