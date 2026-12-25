"""Tables in PDFs, as Markdown.

A PDF holds no tables, only pieces of text at positions. Read line by line, an empty cell disappears ("KX-102 A1": is A1 the
stock or the shelf?) and nothing says which line names the columns. Here, lines of three or more pieces that stand under
each other become a Markdown table, which the rest of DocChat understands (rag.tables, rag.rows), and so do lines of two
pieces under two bold column names. Anything that doesn't line up is left as the text it was."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

MIN_COLUMNS = 3  # two columns are often no table (a list of contents), so they need bold names
MIN_ROWS = 3  # with the line of column names
HEADING_SIZE = 1.15  # of the size of a table's text: a line this large is no row of it
MAX_PAIR_CHARS = 60  # longer texts side by side are two columns of prose
CELL_GAP = 0.6  # of the font size: a wider gap ends a cell; the space between words is about 0.3


@dataclass
class Cell:
    x0: float
    x1: float
    text: str
    size: float


@dataclass
class Table:
    columns: list[tuple[float, float]]
    head: list[str]  # the first row
    names: bool  # does the first row name the columns?
    rows: list[list[str]]  # the others
    used: list[int] = field(default_factory=list)  # indexes of the lines it was made from

    def continues(self, other: Table) -> bool:
        """Is this the rest of `other`, from the page before: as many columns, in the same places?"""
        return len(self.columns) == len(other.columns) and all(
            a0 < b1 and b0 < a1 for (a0, a1), (b0, b1) in zip(self.columns, other.columns, strict=True))

    def markdown(self) -> list[str]:
        head, rows = (self.head, self.rows) if self.names else ([""] * len(self.head), [self.head, *self.rows])
        return [as_row(head), "|" + "---|" * len(head), *map(as_row, rows)]


def as_row(cells: list[str]) -> str:
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def text_width(text: str, size: float) -> float:
    """About how wide a text is: a PDF gives where a piece starts, not where it ends."""
    width = 0.0
    for c in text:
        if c.isdigit():
            width += 0.55
        elif c in " .,:;'|!ijlft()[]I-":
            width += 0.29
        elif c.isupper() or c in "mw@%":
            width += 0.7
        else:
            width += 0.52
    return width * size


def cells_of(runs: list[tuple[float, str, float]]) -> list[Cell]:
    """The cells of one line from its pieces (x, text, size), left to right; [] when the pieces aren't in that order."""
    cells: list[Cell] = []
    space = ""  # Word writes some spaces as a piece of their own
    for x, text, size in runs:
        if not text.strip():
            space = " " if text else space
            continue
        end = x + text_width(text.strip(), size)  # pypdf puts a space before pieces
        if cells and x < cells[-1].x0:
            return []
        if cells and x - cells[-1].x1 < CELL_GAP * size:
            cells[-1].text += space + text
            cells[-1].x1 = max(end, cells[-1].x1)
        else:
            cells.append(Cell(x, end, text, size))
        space = ""
    for cell in cells:
        cell.text = " ".join(cell.text.split())
    return cells


def _columns(rows: list[list[Cell]]) -> tuple[list[tuple[float, float]], int]:
    """Where the columns are, from rows that fill all of them, and how many of these rows agree with each other."""
    columns = [(c.x0, c.x1) for c in rows[0]]
    for n, row in enumerate(rows[1:], 1):
        wider = [(min(a, c.x0), max(b, c.x1)) for (a, b), c in zip(columns, row, strict=True)]
        if any(left[1] > right[0] for left, right in zip(wider, wider[1:], strict=False)):
            return columns, n
        columns = wider
    return columns, len(rows)


def _places(cells: list[Cell], columns: list[tuple[float, float]]) -> list[int] | None:
    """The column of each cell, or None when a cell lies over two columns or two cells in one."""
    places = []
    for cell in cells:
        end = _end(cell)
        over = [i for i, (a, b) in enumerate(columns) if cell.x0 < b and end > a]
        if len(over) > 1:
            return None
        places.append(over[0] if over else min(range(len(columns)), key=lambda i: max(columns[i][0] - end, cell.x0 - columns[i][1])))
    return places if places == sorted(set(places)) else None


def _columns_from_names(lines: list[tuple[float, list[Cell]]]) -> tuple[list[tuple[float, float]], int] | None:
    """The columns when the first line names them all, and how many lines fit them. Needed when few other lines fill every
    column: cells are empty, or their text goes on over several lines. None unless every cell stands in one column."""
    columns = [(c.x0, c.x1) for c in lines[0][1]]
    apart: list[Cell] = []  # under no name so far: a name can be narrower than what stands below it
    end = len(lines)
    for n, (_, cells) in enumerate(lines[1:], 1):
        over = [[i for i, (a, b) in enumerate(columns) if c.x0 < b and _end(c) > a] for c in cells]
        if len(cells) > len(columns) or any(len(o) > 1 for o in over):
            end = n
            break
        for c, o in zip(cells, over, strict=True):
            if o:
                columns[o[0]] = (min(columns[o[0]][0], c.x0), max(columns[o[0]][1], _end(c)))
            else:
                apart.append(c)
    if any(sum(c.x0 < b and _end(c) > a for a, b in columns) != 1 for c in apart) or any(
            left[1] > right[0] for left, right in zip(columns, columns[1:], strict=False)):
        return None
    return columns, end


def _end(cell: Cell) -> float:
    return cell.x0 + 0.93 * (cell.x1 - cell.x0)  # its width is an estimate


def _pitch(lines: list[tuple[float, list[Cell]]], full: list[int]) -> float:
    """The usual distance between two rows, from full ones that follow each other; 0 when there are none."""
    steps = [abs(lines[a][0] - lines[b][0]) for a, b in zip(full, full[1:], strict=False) if b == a + 1]
    return statistics.median(steps) if steps else 0.0


def _table_at(lines: list[tuple[float, list[Cell]]], bold: list[bool], known: list[tuple[float, float]] | None = None) -> Table | None:
    """The table in the first lines (y, cells), or None. `known`: the columns of the table the page before ended with, when
    these lines may be the rest of it. Few of them may fill every column."""
    counts = [len(cells) for _, cells in lines]
    if known:
        least = min(MIN_COLUMNS, len(known))
        return _read_rows(lines, bold, known, 0, len(lines), _pitch(lines, [i for i, n in enumerate(counts) if n >= least]), rest=True)
    if named := _columns_from_names(lines):
        columns, end = named
        full = [i for i in range(1, end) if counts[i] >= MIN_COLUMNS]
        if table := _read_rows(lines, bold, columns, 0, end, _pitch(lines, full)):
            return table
    often = [n for n in set(counts) if n >= MIN_COLUMNS and counts.count(n) >= 2]
    for width in sorted(often, key=lambda n: (counts.count(n) >= MIN_ROWS, n), reverse=True):
        if table := _table_of(width, lines, bold, counts):
            return table
    return None


def _table_of(width: int, lines: list[tuple[float, list[Cell]]], bold: list[bool], counts: list[int]) -> Table | None:
    """The first table with `width` columns."""
    full = [i for i, n in enumerate(counts) if n == width]
    columns, agree = _columns([lines[i][1] for i in full])
    if agree < 2:
        return None
    end = full[agree] if agree < len(full) else len(lines)
    full = full[:agree]
    pitch = _pitch(lines, full)
    start = full[0]
    if start and counts[start - 1] >= 2 and _places(lines[start - 1][1], columns) and (
            0 < lines[start - 1][0] - lines[start][0] <= 1.6 * pitch):
        start -= 1  # a line of column names whose first cell is empty
    if start and counts[start - 1] > width:
        return None  # rows with different empty cells: which columns they are in would be a guess
    return _read_rows(lines, bold, columns, start, end, pitch)


def _pair_table_at(lines: list[tuple[float, list[Cell]]], bold: list[bool]) -> Table | None:
    """The table of two columns whose bold names are the first line, or None."""
    if not bold[0] or bold[1:2] != [False] or any(c.isdigit() for cell in lines[0][1] for c in cell.text):
        return None
    size = lines[0][1][0].size
    steps = [a - b for (a, _), (b, _) in zip(lines, lines[1:], strict=False)]
    near = next((n for n, step in enumerate(steps) if n and not -5 * size < step < 5 * size), len(steps))  # then a footer
    lines = lines[:near + 1]
    if named := _columns_from_names(lines):
        columns, end = named
    else:  # names in the middle of wide cells stand over neither column
        full = [i for i in range(1, len(lines)) if len(lines[i][1]) == 2]
        columns, agree = _columns([lines[i][1] for i in full]) if full else ([], 0)
        if agree < 2:
            return None
        end = full[agree] if agree < len(full) else len(lines)
    table = _read_rows(lines, bold, columns, 0, end, _pitch(lines, [i for i in range(1, end) if len(lines[i][1]) == 2]))
    if table is None or not table.names or all(statistics.median(len(r[c]) for r in table.rows) > MAX_PAIR_CHARS for c in (0, 1)):
        return None
    return table


def cut_short(lines: list[tuple[float, list[Cell]]], table: Table) -> bool:
    """Does the line after the table look like a row of it that couldn't be split into its cells? It stands as close as the
    rows do. The table isn't whole then, and nothing may be added up from it."""
    after = table.used[-1] + 1
    if after >= len(lines) or not (cells := lines[after][1]):
        return False
    steps = [lines[a][0] - lines[b][0] for a, b in zip(table.used, table.used[1:], strict=False)]
    step = lines[after - 1][0] - lines[after][0]
    if step <= 0 or not steps or cells[0].size >= HEADING_SIZE * max(c.size for i in table.used for c in lines[i][1]):
        return False
    # Rows of several lines stand further apart, as far as the text after the table, but that starts left of the cells.
    starts = [lines[i][1][0].x0 for i in table.used]
    return step <= 1.3 * statistics.median(steps) or step <= 1.3 * max(steps) and any(abs(cells[0].x0 - x) < 1 for x in starts)


def near_line(y: float, heights: list[float], distance: float) -> bool:
    return any(abs(y - h) < distance for h in heights)


def _read_rows(lines: list[tuple[float, list[Cell]]], bold: list[bool], columns: list[tuple[float, float]], start: int,
               end: int, pitch: float, rest: bool = False) -> Table | None:
    """The table in lines[start:end], or in as many of them as fit the columns; None when too few do. `rest`: these may be the
    last rows of the table on the page before, so one or two are enough when they fill every column
    (the names on top may lack the first)."""
    rows: list[dict[int, str]] = []
    made_from: list[list[int]] = []
    heights: list[float] = []  # of the last row's lines
    largest = 0.0  # size of the table's text
    last = -1  # column the last row was filled up to
    for i in range(start, end):
        y, cells = lines[i]
        places = _places(cells, columns) if cells else None
        if places is None:
            if rows and len(cells) > len(columns) and near_line(y, heights, 1.6 * pitch):
                return None  # a row with more cells than columns: these aren't the table's columns
            break
        size = cells[0].size
        if rows and _starts_another(cells, bold[i], rows, any(bold[n] for n in made_from[-1]), largest):
            break
        largest = max(largest, *(c.size for c in cells))
        # Cells are written one after the other, so text further right belongs to the same row unless it is lower. A cell
        # of several lines may start above the others.
        if rows and places[0] > last and y > min(heights) - 0.6 * (pitch or 1.5 * size):
            rows[-1].update({p: c.text for p, c in zip(places, cells, strict=True)})
        elif rows and places == [last] and 0 < heights[-1] - y < min(0.9 * pitch or 1.5 * size, 1.5 * size):
            # The text of a cell goes on in a second line; a code may be cut after its hyphen ("KX-", "100").
            rows[-1][last] += ("" if rows[-1][last].endswith("-") else " ") + cells[0].text
        elif rows and not 0 < min(heights) - y < max(2.5 * pitch, 5 * size):
            break  # far below, or back up the page: a footer or header
        else:
            rows.append({p: c.text for p, c in zip(places, cells, strict=True)})
            made_from.append([])
            heights = []
        heights.append(y)
        last = places[-1]
        made_from[-1].append(i)
    while rows and len(rows[-1]) == 1:  # more likely the text after the table
        rows.pop()
        made_from.pop()
    filled = [len(r) for r in rows]
    if len(rows) < MIN_ROWS and not (rest and rows and all(n == len(columns) for n in filled[1:] or filled)) or sum(n >= 2 for n in filled) < 0.7 * len(rows) or (
            sum(n >= min(MIN_COLUMNS, len(columns)) for n in filled) < 0.5 * len(rows)):
        return None
    width = len(columns)
    texts = [[r.get(c, "") for c in range(width)] for r in rows]
    first = [t for t in texts[0] if t]
    body_bold = [bold[i] for used in made_from[1:] for i in used]
    names = len(first) >= width - 1 and (
        all(bold[i] for i in made_from[0]) and not all(body_bold) or not any(any(c.isdigit() for c in t) for t in first))
    return Table(columns, texts[0], names, texts[1:], [i for used in made_from for i in used])


def _starts_another(cells: list[Cell], bold: bool, rows: list[dict[int, str]], after_bold: bool, largest: float) -> bool:
    """Is this line no row, but the heading or the column names of the next table? Two tables with the same columns under
    each other ("Porto", "Bergen") were read as one, and the second town's rows as the first one's."""
    texts = [c.text for c in cells]
    if len(cells) == 1:
        return cells[0].size >= HEADING_SIZE * largest
    if texts == list(rows[0].values()) and not any(c.isdigit() for t in texts for c in t):
        return len(rows) > 1
    # On the next page the first row isn't the names: bold ones, below a line of one cell.
    return bold and not after_bold and len(rows) > 1 and len(rows[-1]) == 1 and not any(c.isdigit() for t in texts for c in t)


def _add_names_above(table: Table, above: tuple[float, list[Cell]], first_y: float, bold: bool) -> bool:
    """Take the line above a table of three columns as its names when only the first is missing: "| | 2023 | 2024 |"."""
    y, cells = above
    if table.names and not bold or len(cells) != len(table.columns) - 1 or not 0 < y - first_y < 3 * cells[0].size:
        return False
    if _places(cells, table.columns) != list(range(1, len(table.columns))):
        return False
    table.head, table.rows, table.names = ["", *(c.text for c in cells)], [table.head, *table.rows], True
    return True


def find_tables(lines: list[tuple[float, list[Cell]]], bold: list[bool], before: Table | None = None) -> list[Table]:
    """The tables among a page's lines, given as (height on the page, cells) in reading order. `before`: the table that
    ended the page before, which may go on here, below a running header."""
    tables = []
    i = 0
    for start in range(min(3, len(lines))):
        table = _table_at(lines[start:], bold[start:], before.columns) if before else None
        if table and table.used[0] == 0:
            table.used = [start + n for n in table.used]
            tables.append(table)
            i = table.used[-1] + 1
            break
    while i < len(lines):
        if len(lines[i][1]) < 2:
            i += 1
            continue
        size = max(c.size for c in lines[i][1])
        end = next((n for n in range(i, len(lines)) if not (cells := lines[n][1]) or len(cells) == 1 and cells[0].size >= HEADING_SIZE * size),
                   len(lines))  # a heading ends it, and what stands below it has columns of its own
        pair = len(lines[i][1]) == 2
        table = _pair_table_at(lines[i:end], bold[i:end]) if pair else _table_at(lines[i:end], bold[i:end])
        if table is None:
            i += 1
            continue
        table.used = [i + n for n in table.used]
        for earlier in find_tables(lines[i:table.used[0]], bold[i:table.used[0]]):  # one with fewer columns
            earlier.used = [i + n for n in earlier.used]
            tables.append(earlier)
        done = tables[-1].used[-1] if tables else -1
        first = table.used[0]
        if first - 1 > done and _add_names_above(table, lines[first - 1], lines[first][0], bold[first - 1]):
            table.used.insert(0, first - 1)
        tables.append(table)
        i = table.used[-1] + 1
    return tables
