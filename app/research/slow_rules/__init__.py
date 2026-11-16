"""Slow rules: the pre-registered intraday-momentum family and its one strict test.

The rules, data, costs and pass bar are fixed in ``docs/SLOW_RULES_PREREGISTRATION.md``
(checked by hash in :mod:`.prereg`). :mod:`.bars` holds one-minute bars and New York
sessions, :mod:`.rules` the six rules, :mod:`.evaluate` the test and its verdict,
:mod:`.local_bars` builds bars from the project's own recordings, :mod:`.forward`
records every rule day by day from the pre-registration on, and :mod:`.service` runs it
all without a person. Research and paper only: nothing here can place an order.
"""
