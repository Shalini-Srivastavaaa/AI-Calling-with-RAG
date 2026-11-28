// Text for the summary popup on the Calls page. When OpenAI wrote a structured analysis it is shown field by field;
// otherwise (Gemini fallback, older calls) just the summary text.

const words = (value) => (value || '').replace(/_/g, ' ');
const bullets = (items) => (items && items.length ? items.map((i) => `  - ${i}`).join('\n') : '  (none)');

export function formatSummary(summary, analysis) {
  if (!analysis) return summary || 'No summary available';
  return [
    analysis.summary,
    '',
    `Caller wanted: ${analysis.caller_intent}`,
    `Sentiment: ${analysis.sentiment}`,
    `Outcome: ${words(analysis.outcome)}`,
    `Follow-up needed: ${analysis.follow_up_needed ? 'yes' : 'no'}`,
    '',
    `Topics: ${analysis.topics && analysis.topics.length ? analysis.topics.join(', ') : '(none)'}`,
    '',
    'Action items:',
    bullets(analysis.action_items),
    '',
    'Questions the assistant could not answer:',
    bullets(analysis.unanswered_questions),
  ].join('\n');
}
