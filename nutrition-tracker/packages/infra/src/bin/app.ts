#!/usr/bin/env node
import 'source-map-support/register';
import * as cdk from 'aws-cdk-lib';
import { NutritionStack } from '../lib/nutrition-stack';

const app = new cdk.App();
const environment = String(app.node.tryGetContext('environment') ?? 'dev');
const account = process.env.CDK_DEFAULT_ACCOUNT;
const region = process.env.CDK_DEFAULT_REGION ?? 'eu-west-1';

new NutritionStack(app, `NutritionTracker-${environment}`, {
  env: { account, region },
  environmentName: environment,
  description: 'Low-cost serverless nutrition tracker (S3/CloudFront + API Gateway + Lambda + DynamoDB)',
});
