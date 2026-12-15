"""Deterministic phone alignment with explicit edit operations and positions."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AlignmentStep:
  operation: str
  reference_phone: str | None
  predicted_phone: str | None
  reference_index: int | None
  predicted_index: int | None

  def to_dict(self) -> dict[str, str | int | None]:
    return asdict(self)


def align_phones(reference: list[str], hypothesis: list[str]) -> list[AlignmentStep]:
  """Align with the Phase 1 substitution/deletion/insertion tie order."""
  rows, columns = len(hypothesis) + 1, len(reference) + 1
  distance = [[0] * columns for _ in range(rows)]
  for row in range(rows):
    distance[row][0] = row
  for column in range(columns):
    distance[0][column] = column
  for row in range(1, rows):
    for column in range(1, columns):
      distance[row][column] = min(
        distance[row - 1][column] + 1,
        distance[row][column - 1] + 1,
        distance[row - 1][column - 1]
        + int(hypothesis[row - 1] != reference[column - 1]),
      )
  aligned: list[AlignmentStep] = []
  row, column = rows - 1, columns - 1
  while row or column:
    if (
      row
      and column
      and hypothesis[row - 1] == reference[column - 1]
      and distance[row][column] == distance[row - 1][column - 1]
    ):
      aligned.append(
        AlignmentStep(
          "match", reference[column - 1], hypothesis[row - 1], column - 1, row - 1
        )
      )
      row -= 1
      column -= 1
    elif row and column and distance[row][column] == distance[row - 1][column - 1] + 1:
      aligned.append(
        AlignmentStep(
          "substitution",
          reference[column - 1],
          hypothesis[row - 1],
          column - 1,
          row - 1,
        )
      )
      row -= 1
      column -= 1
    elif column and distance[row][column] == distance[row][column - 1] + 1:
      aligned.append(
        AlignmentStep("deletion", reference[column - 1], None, column - 1, None)
      )
      column -= 1
    else:
      aligned.append(
        AlignmentStep("insertion", None, hypothesis[row - 1], None, row - 1)
      )
      row -= 1
  return list(reversed(aligned))
