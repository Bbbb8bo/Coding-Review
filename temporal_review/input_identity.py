"""Validation and identity summaries for sequential review batches."""

_FIELDS = ("whole", "tail", "future")
_KEYS = ("sample_id", "role") + _FIELDS
_ROLES = ("train", "select", "assess")
_HEX = frozenset("0123456789abcdef")
def _valid_id(value):
    return type(value) is str and bool(value) and not any(c.isspace() for c in value)
def _valid_digest(value):
    return type(value) is str and len(value) == 64 and all(c in _HEX for c in value)

def _checked(record, roles):
    if (type(record) is not dict or len(record) != 5 or any(
            type(k) is not str or k not in _KEYS for k in record)):
        raise ValueError("record must be a dict with the five identity fields")
    if not _valid_id(record["sample_id"]):
        raise ValueError("invalid sample_id")
    if type(record["role"]) is not str or record["role"] not in roles:
        raise ValueError("invalid role")
    for field in _FIELDS:
        if not _valid_digest(record[field]):
            raise ValueError("invalid " + field)
    return record["sample_id"], record["role"]

def _components(rows):
    parent = list(range(len(rows)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for field in _FIELDS:
        first = {}
        for index, record in enumerate(rows):
            digest = record[field]
            if digest not in first:
                first[digest] = index
                continue
            left, right = find(index), find(first[digest])
            # Linking the larger root to the smaller keeps the component minimum.
            if left != right:
                parent[max(left, right)] = min(left, right)
    return [find(index) for index in range(len(rows))]
def audit_identity(expected, rows, prior):
    """Validate one batch and summarize cross-batch reuse, repeats, and linkage."""
    if type(expected) is not list or not expected or any(not _valid_id(x) for x in expected):
        raise ValueError("expected must be a non-empty list of valid sample_ids")
    expected_ids = set(expected)
    if len(expected_ids) != len(expected):
        raise ValueError("expected sample_id must be unique")
    if type(rows) is not list or type(prior) is not list:
        raise ValueError("rows and prior must be lists")
    if len(rows) != len(expected):
        raise ValueError("rows must match expected sample_ids in order")
    for index, record in enumerate(rows):
        if _checked(record, ("test",))[0] != expected[index]:
            raise ValueError("rows sample_id must match expected order")
    prior_ids = set()
    history = {role: {field: set() for field in _FIELDS} for role in _ROLES}
    for record in prior:
        sample_id, role = _checked(record, _ROLES)
        if sample_id in expected_ids or sample_id in prior_ids:
            raise ValueError("sample_id must be unique across inputs")
        prior_ids.add(sample_id)
        for field in _FIELDS:
            history[role][field].add(record[field])
    distinct = {field: set() for field in _FIELDS}
    repeated = {field: set() for field in _FIELDS}
    for record in rows:
        for field in _FIELDS:
            if record[field] in distinct[field]:
                repeated[field].add(record[field])
            else:
                distinct[field].add(record[field])
    return {
        "cross": {role: {field: len(history[role][field] & distinct[field])
                         for field in _FIELDS} for role in _ROLES},
        "repeats": {field: len(repeated[field]) for field in _FIELDS},
        "components": _components(rows),
    }
