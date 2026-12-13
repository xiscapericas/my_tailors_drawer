# Infrastructure (AWS CDK)

Deploys:

- S3 website bucket + CloudFront (OAC, SPA fallback)
- Private upload bucket (SSE, 14-day lifecycle)
- DynamoDB on-demand table with TTL
- HTTP API + four Lambdas (`recordApi`, `uploadApi`, `assessmentApi`, `processUpload`)
- $20/month cost budget

## Commands

```bash
# from repo root
npm install
npm run build
cd packages/infra
npx cdk bootstrap   # once per account/region
npm run deploy:dev
```

Then sync the frontend:

```bash
API_URL=<ApiUrl output> \
BUCKET=<WebsiteBucketName output> \
DISTRIBUTION_ID=<CloudFrontDistributionId output> \
../../scripts/deploy-frontend.sh
```

Set `AI_PROVIDER=bedrock` and `BEDROCK_MODEL_ID=...` in the environment before deploy to enable Bedrock extraction (default is mock).
