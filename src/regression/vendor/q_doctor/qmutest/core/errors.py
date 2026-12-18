class QMuTestError(Exception):
    pass


class CircuitLoadError(QMuTestError):
    pass


class MutantLoadError(QMuTestError):
    pass


class ConfigError(QMuTestError):
    pass
