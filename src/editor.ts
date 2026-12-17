import {Compartment, EditorState} from '@codemirror/state'
import {EditorView, keymap, placeholder, drawSelection, type ViewUpdate} from '@codemirror/view'
import {defaultKeymap, history, historyKeymap, insertTab} from '@codemirror/commands'
import {search, searchKeymap} from '@codemirror/search'

export interface Doc {
  id: string
  name: string
  path: string | null
  text: string
  warning: string | null
  dirty: boolean
  newline: string
  bom: boolean
  anchor: number
  head: number
  scroll: number
}

export interface Workspace { docs: Doc[]; active: string; wrap: boolean }

export const wrapping = new Compartment()
export const wrapMode = (on: boolean) => on ? EditorView.lineWrapping : []

export function stateFor(doc: Doc, wrap: boolean, update: (v: ViewUpdate) => void) {
  const clamp = (pos: number) => Math.min(doc.text.length, Math.max(0, pos))
  return EditorState.create({
    doc: doc.text,
    selection: {anchor: clamp(doc.anchor), head: clamp(doc.head)},
    extensions: [
      history(), drawSelection(), search({top: true}),
      keymap.of([{key: 'Tab', run: insertTab}, ...searchKeymap, ...historyKeymap, ...defaultKeymap]),
      EditorView.contentAttributes.of({
        'aria-label': 'Plaintext editor', spellcheck: 'false', autocorrect: 'off',
        autocapitalize: 'off', autocomplete: 'off'
      }),
      wrapping.of(wrapMode(wrap)),
      placeholder('Start writing…'),
      EditorView.darkTheme.of(true),
      EditorView.updateListener.of(update)
    ]
  })
}

const segmenter = new Intl.Segmenter('en-GB', {granularity: 'word'})
const encoder = new TextEncoder()
export function counts(state: EditorState, doc: Doc) {
  const text = state.doc.toString()
  let words = 0, chars = 0
  for (const part of segmenter.segment(text)) if (part.isWordLike) words++
  for (const _ of text) chars++
  const size = encoder.encode(text).length + (doc.bom ? 3 : 0)
    + (doc.newline.length - 1) * (state.doc.lines - 1)
  return {words, chars, size}
}
