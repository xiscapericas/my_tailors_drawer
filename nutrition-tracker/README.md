# Nutrition Tracker

Personal wellness nutrition tracker: daily calories & activity, goals comparison, traffic-light assessments, and AI-assisted screenshot extraction.

## Architecture

- **Frontend**: Vite + React + TypeScript SPA → S3 + CloudFront
- **API**: API Gateway HTTP API + Lambda functions
- **Data**: DynamoDB (on-demand), private S3 for screenshots
- **AI**: Bedrock (or mock) adapter behind `processUpload`
- **IaC**: AWS CDK

Recommendations are educational wellness guidance, not medical advice.

## Packages

| Package | Role |
|---------|------|
| `@nutrition/shared` | Zod schemas, assessment engine, keys |
| `@nutrition/frontend` | Static web app / PWA |
| `@nutrition/backend` | Lambda handlers + local API server |
| `@nutrition/infra` | CDK stacks |

## Local development

```bash
cd nutrition-tracker
npm install
npm run dev
```

- Web: http://localhost:5173
- API: http://localhost:3001 (in-memory store; no AWS required)

Set `VITE_API_BASE_URL=http://localhost:3001` in `packages/frontend/.env.local` if needed (defaults already point there).

## Deploy (dev)

Prerequisites: AWS CLI credentials, Node 20+, CDK bootstrap once per account/region.

```bash
npm run deploy:dev
```

After deploy, build the frontend with the API URL and upload to the website bucket (or use the CDK asset upload step documented in `packages/infra`).

## Cost controls

DynamoDB on-demand, short Lambda timeouts, S3 lifecycle on abandoned uploads, CloudWatch log retention, and a monthly budget alert are included in the stack.
