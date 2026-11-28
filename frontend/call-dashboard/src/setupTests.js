// Adds DOM matchers such as toHaveTextContent
import '@testing-library/jest-dom';

// React Router 7 needs these, and jest 27's jsdom (used by Create React App 5) does not provide them
const { TextEncoder, TextDecoder } = require('util');
global.TextEncoder = TextEncoder;
global.TextDecoder = TextDecoder;
