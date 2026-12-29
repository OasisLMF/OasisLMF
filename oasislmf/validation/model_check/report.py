__all__ = [
    'CheckReport',
    'Finding',
    'ERROR',
    'WARNING',
    'INFO',
]

from contextlib import contextmanager
from dataclasses import dataclass, field

ERROR = 'ERROR'
WARNING = 'WARNING'
INFO = 'INFO'

_LEVEL_ORDER = {ERROR: 0, WARNING: 1, INFO: 2}


@dataclass
class Finding:
    level: str
    check: str
    message: str
    count: int = 0
    examples: list = field(default_factory=list)
    more: int = 0

    def to_dict(self):
        return {'level': self.level, 'check': self.check, 'message': self.message,
                'count': self.count, 'examples': [str(e) for e in self.examples], 'more': self.more}


class CheckReport:
    MAX_EXAMPLES = 10

    def __init__(self):
        self.findings = []
        self.passed = []

    def add(self, level, check, message, examples=None, count=None, examples_total=None):
        """Record a finding.

        Args:
            level (str): ERROR, WARNING or INFO.
            check (str): name of the check.
            message (str): what was found.
            examples (iterable, optional): example values; only the first ``MAX_EXAMPLES`` are kept.
            count (int, optional): how many things were found; defaults to the number of examples.
            examples_total (int, optional): how many example values there are in all, for the "+N more" note. Defaults to
                ``count``, which is right when each counted thing is a possible example. Give it when the examples are in
                other units than ``count``, e.g. distinct areaperils for a count of items.
        """
        examples = list(examples) if examples is not None else []
        count = len(examples) if count is None else count
        shown = examples[:self.MAX_EXAMPLES]
        total = count if examples_total is None else examples_total
        self.findings.append(Finding(level, check, message, count=count, examples=shown, more=max(total - len(shown), 0)))

    def error(self, check, message, examples=None, count=None, examples_total=None):
        self.add(ERROR, check, message, examples, count, examples_total)

    def warning(self, check, message, examples=None, count=None, examples_total=None):
        self.add(WARNING, check, message, examples, count, examples_total)

    def info(self, check, message, examples=None, count=None, examples_total=None):
        self.add(INFO, check, message, examples, count, examples_total)

    def ok(self, check):
        self.passed.append(check)

    @contextmanager
    def errors_as_warnings(self, reason, keep=(), keep_reason=''):
        """Record the ERROR findings added inside the ``with`` block as WARNING, with ``reason`` appended to their message.

        Args:
            reason (str): when the finding would be an error.
            keep (container): checks whose findings stay ERROR.
            keep_reason (str): why, appended to the message of those instead of ``reason``.

        Yields:
            CheckReport: this report.
        """
        start = len(self.findings)
        try:
            yield self
        finally:
            for finding in self.findings[start:]:
                if finding.level == ERROR:
                    kept = finding.check in keep
                    finding.level = ERROR if kept else WARNING
                    finding.message = f'{finding.message}; {keep_reason if kept else reason}'

    def missing(self, check, message, missing_values, level=ERROR):
        """Record a finding if ``missing_values`` is non-empty, else mark ``check`` as passed."""
        missing_values = sorted(missing_values)
        if missing_values:
            self.add(level, check, message, missing_values, count=len(missing_values))
        else:
            self.ok(check)

    @property
    def errors(self):
        return [f for f in self.findings if f.level == ERROR]

    @property
    def warnings(self):
        return [f for f in self.findings if f.level == WARNING]

    def to_dict(self):
        return {
            'errors': len(self.errors),
            'warnings': len(self.warnings),
            'passed': sorted(set(self.passed)),
            'findings': [f.to_dict() for f in self.sorted_findings()],
        }

    def sorted_findings(self):
        return sorted(self.findings, key=lambda f: (_LEVEL_ORDER[f.level], f.check))

    def format(self):
        lines = []
        for f in self.sorted_findings():
            count = f' ({f.count})' if f.count else ''
            lines.append(f'[{f.level}] {f.check}: {f.message}{count}')
            if f.examples:
                more = f' ... +{f.more} more' if f.more else ''
                lines.append(f'    e.g. {", ".join(str(e) for e in f.examples)}{more}')
        lines.append(f'{len(set(self.passed))} checks passed, {len(self.warnings)} warnings, {len(self.errors)} errors')
        return '\n'.join(lines)
