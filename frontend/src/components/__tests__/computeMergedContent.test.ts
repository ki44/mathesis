import type * as Monaco from 'monaco-editor'
import { describe, expect, it } from 'vitest'
import { computeMergedContent } from '../FileView'

function hunk(
  originalStartLineNumber: number,
  originalEndLineNumber: number,
  modifiedStartLineNumber: number,
  modifiedEndLineNumber: number,
): Monaco.editor.ILineChange {
  return {
    originalStartLineNumber,
    originalEndLineNumber,
    modifiedStartLineNumber,
    modifiedEndLineNumber,
    charChanges: undefined,
  }
}

describe('computeMergedContent', () => {
  it('inserts into an empty original file without adding a leading blank line', () => {
    expect(computeMergedContent([{ accepted: true }], [hunk(1, 0, 1, 2)], '', 'line1\nline2')).toBe('line1\nline2')
    expect(computeMergedContent([{ accepted: true }], [hunk(1, 1, 1, 2)], '', 'line1\nline2')).toBe('line1\nline2')
    expect(computeMergedContent([{ accepted: false }], [hunk(1, 1, 1, 2)], '', 'line1\nline2')).toBe('')
  })

  it('applies pure deletions and multi-hunk selections without line index drift', () => {
    const original = 'a\nb\nc\nd'
    const modified = 'A\nc\nd\ne'
    const hunks = [
      hunk(1, 2, 1, 1), // replace a,b with A
      hunk(4, 0, 4, 4), // insert e after d
    ]

    expect(computeMergedContent([{ accepted: true }, { accepted: true }], hunks, original, modified)).toBe('A\nc\nd\ne')
    expect(computeMergedContent([{ accepted: false }, { accepted: true }], hunks, original, modified)).toBe('a\nb\nc\nd\ne')
    expect(computeMergedContent([{ accepted: true }], [hunk(2, 3, 1, 0)], original, 'a\nd')).toBe('a\nd')
  })
})
