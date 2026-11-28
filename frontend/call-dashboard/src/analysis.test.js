import { formatSummary } from './analysis';

const analysis = {
  summary: 'The caller asked about specialist fees and a discount, then asked to book.',
  caller_intent: 'find out the consultation price',
  topics: ['consultation fee', 'discount', 'booking'],
  sentiment: 'neutral',
  outcome: 'partially_resolved',
  action_items: ['Call back to confirm the appointment'],
  unanswered_questions: ['Is there any discount?'],
  follow_up_needed: true,
};

test('shows every structured field', () => {
  const text = formatSummary('plain', analysis);
  expect(text).toContain('The caller asked about specialist fees');
  expect(text).toContain('Caller wanted: find out the consultation price');
  expect(text).toContain('Sentiment: neutral');
  expect(text).toContain('Outcome: partially resolved');
  expect(text).toContain('Follow-up needed: yes');
  expect(text).toContain('Topics: consultation fee, discount, booking');
  expect(text).toContain('  - Call back to confirm the appointment');
  expect(text).toContain('  - Is there any discount?');
});

test('empty lists read as none', () => {
  const text = formatSummary('x', { ...analysis, topics: [], action_items: [], unanswered_questions: [], follow_up_needed: false });
  expect(text).toContain('Topics: (none)');
  expect(text).toContain('Action items:\n  (none)');
  expect(text).toContain('Follow-up needed: no');
});

test('falls back to the plain summary when there is no analysis', () => {
  expect(formatSummary('Plain Gemini summary', null)).toBe('Plain Gemini summary');
  expect(formatSummary(null, null)).toBe('No summary available');
});
