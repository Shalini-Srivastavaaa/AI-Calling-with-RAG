import { render, screen } from '@testing-library/react';
import App from './App';

beforeEach(() => {
  global.fetch = jest.fn(() => Promise.resolve({ json: () => Promise.resolve([]) }));
});

test('renders the dashboard shell and the default page', async () => {
  render(<App />);
  expect(screen.getByText('AI Calling with RAG')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'Knowledge Base' })).toBeInTheDocument();
  expect(await screen.findByRole('heading', { name: 'Outbound Assistants' })).toBeInTheDocument();
});

test('has one navigation link per page, with analytics merged into a single page', () => {
  render(<App />);
  expect(screen.getAllByRole('link').map(a => a.textContent)).toEqual(
    ['Outbound', 'Inbound', 'Knowledge Base', 'Calls', 'Analytics']);
});
