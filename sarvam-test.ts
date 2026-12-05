import 'dotenv/config';
import { SarvamAIClient } from 'sarvamai';

const apiKey = process.env.SARVAM_API_KEY;
if (!apiKey) {
  throw new Error('SARVAM_API_KEY is missing from environment.');
}

const client = new SarvamAIClient({ apiSubscriptionKey: apiKey });

const response = await client.chat.completions({
  model: 'sarvam-105b',
  messages: [{ role: 'user', content: 'Hello! Reply in one short sentence.' }],
});

console.log(response.choices[0]?.message?.content ?? '');
