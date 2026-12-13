import * as path from 'node:path';
import * as cdk from 'aws-cdk-lib';
import * as budgets from 'aws-cdk-lib/aws-budgets';
import * as cloudfront from 'aws-cdk-lib/aws-cloudfront';
import * as origins from 'aws-cdk-lib/aws-cloudfront-origins';
import * as dynamodb from 'aws-cdk-lib/aws-dynamodb';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import { NodejsFunction, type NodejsFunctionProps } from 'aws-cdk-lib/aws-lambda-nodejs';
import * as logs from 'aws-cdk-lib/aws-logs';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as s3n from 'aws-cdk-lib/aws-s3-notifications';
import * as apigwv2 from 'aws-cdk-lib/aws-apigatewayv2';
import { HttpLambdaIntegration } from 'aws-cdk-lib/aws-apigatewayv2-integrations';
import { Construct } from 'constructs';

export interface NutritionStackProps extends cdk.StackProps {
  environmentName: string;
}

export class NutritionStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props: NutritionStackProps) {
    super(scope, id, props);

    const { environmentName } = props;
    const backendRoot = path.join(__dirname, '..', '..', '..', 'backend');
    const sharedRoot = path.join(__dirname, '..', '..', '..', 'shared');

    const websiteBucket = new s3.Bucket(this, 'WebsiteBucket', {
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      encryption: s3.BucketEncryption.S3_MANAGED,
      enforceSSL: true,
      versioned: false,
      removalPolicy:
        environmentName === 'prod' ? cdk.RemovalPolicy.RETAIN : cdk.RemovalPolicy.DESTROY,
      autoDeleteObjects: environmentName !== 'prod',
    });

    const uploadBucket = new s3.Bucket(this, 'UploadBucket', {
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      encryption: s3.BucketEncryption.S3_MANAGED,
      enforceSSL: true,
      cors: [
        {
          allowedMethods: [s3.HttpMethods.PUT, s3.HttpMethods.GET, s3.HttpMethods.HEAD],
          allowedOrigins: ['*'],
          allowedHeaders: ['*'],
          maxAge: 3000,
        },
      ],
      lifecycleRules: [
        {
          id: 'ExpireAbandonedUploads',
          prefix: 'uploads/',
          expiration: cdk.Duration.days(14),
        },
      ],
      removalPolicy:
        environmentName === 'prod' ? cdk.RemovalPolicy.RETAIN : cdk.RemovalPolicy.DESTROY,
      autoDeleteObjects: environmentName !== 'prod',
    });

    const table = new dynamodb.Table(this, 'NutritionTable', {
      partitionKey: { name: 'pk', type: dynamodb.AttributeType.STRING },
      sortKey: { name: 'sk', type: dynamodb.AttributeType.STRING },
      billingMode: dynamodb.BillingMode.PAY_PER_REQUEST,
      pointInTimeRecoverySpecification: { pointInTimeRecoveryEnabled: true },
      timeToLiveAttribute: 'ttl',
      removalPolicy:
        environmentName === 'prod' ? cdk.RemovalPolicy.RETAIN : cdk.RemovalPolicy.DESTROY,
    });

    const commonEnv = {
      STORE_MODE: 'dynamo',
      TABLE_NAME: table.tableName,
      UPLOAD_BUCKET: uploadBucket.bucketName,
      AI_PROVIDER: process.env.AI_PROVIDER ?? 'mock',
      BEDROCK_MODEL_ID: process.env.BEDROCK_MODEL_ID ?? '',
      AI_MODEL: process.env.AI_MODEL ?? 'mock-v1',
      CORS_ORIGIN: '*',
      DEFAULT_SUBJECT_ID: 'local-user',
    };

    const bundling: NodejsFunctionProps['bundling'] = {
      minify: true,
      sourceMap: true,
      target: 'node20',
      externalModules: ['@aws-sdk/*'],
    };

    const logRetention = logs.RetentionDays.ONE_WEEK;

    const recordApi = new NodejsFunction(this, 'RecordApi', {
      entry: path.join(backendRoot, 'src', 'handlers', 'recordApi.ts'),
      handler: 'handler',
      runtime: lambda.Runtime.NODEJS_20_X,
      timeout: cdk.Duration.seconds(20),
      memorySize: 256,
      environment: commonEnv,
      logRetention,
      bundling,
      projectRoot: path.join(backendRoot, '..', '..'),
      depsLockFilePath: path.join(backendRoot, '..', '..', 'package-lock.json'),
    });

    const uploadApi = new NodejsFunction(this, 'UploadApi', {
      entry: path.join(backendRoot, 'src', 'handlers', 'uploadApi.ts'),
      handler: 'handler',
      runtime: lambda.Runtime.NODEJS_20_X,
      timeout: cdk.Duration.seconds(15),
      memorySize: 256,
      environment: commonEnv,
      logRetention,
      bundling,
      projectRoot: path.join(backendRoot, '..', '..'),
      depsLockFilePath: path.join(backendRoot, '..', '..', 'package-lock.json'),
    });

    const assessmentApi = new NodejsFunction(this, 'AssessmentApi', {
      entry: path.join(backendRoot, 'src', 'handlers', 'assessmentApi.ts'),
      handler: 'handler',
      runtime: lambda.Runtime.NODEJS_20_X,
      timeout: cdk.Duration.seconds(20),
      memorySize: 256,
      environment: commonEnv,
      logRetention,
      bundling,
      projectRoot: path.join(backendRoot, '..', '..'),
      depsLockFilePath: path.join(backendRoot, '..', '..', 'package-lock.json'),
    });

    const processUpload = new NodejsFunction(this, 'ProcessUpload', {
      entry: path.join(backendRoot, 'src', 'handlers', 'processUpload.ts'),
      handler: 'handler',
      runtime: lambda.Runtime.NODEJS_20_X,
      timeout: cdk.Duration.seconds(60),
      memorySize: 512,
      environment: commonEnv,
      logRetention,
      bundling,
      projectRoot: path.join(backendRoot, '..', '..'),
      depsLockFilePath: path.join(backendRoot, '..', '..', 'package-lock.json'),
    });

    table.grantReadWriteData(recordApi);
    table.grantReadWriteData(uploadApi);
    table.grantReadWriteData(assessmentApi);
    table.grantReadWriteData(processUpload);
    uploadBucket.grantPut(uploadApi);
    uploadBucket.grantRead(processUpload);
    uploadBucket.grantReadWrite(recordApi);

    processUpload.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['bedrock:InvokeModel', 'bedrock:Converse'],
        resources: ['*'],
      }),
    );

    uploadBucket.addEventNotification(
      s3.EventType.OBJECT_CREATED,
      new s3n.LambdaDestination(processUpload),
      { prefix: 'uploads/' },
    );

    const httpApi = new apigwv2.HttpApi(this, 'HttpApi', {
      apiName: `nutrition-${environmentName}`,
      corsPreflight: {
        allowHeaders: ['content-type', 'authorization', 'x-subject-id', 'x-idempotency-key'],
        allowMethods: [
          apigwv2.CorsHttpMethod.GET,
          apigwv2.CorsHttpMethod.POST,
          apigwv2.CorsHttpMethod.PUT,
          apigwv2.CorsHttpMethod.PATCH,
          apigwv2.CorsHttpMethod.DELETE,
          apigwv2.CorsHttpMethod.OPTIONS,
        ],
        allowOrigins: ['*'],
        maxAge: cdk.Duration.days(1),
      },
    });

    const recordIntegration = new HttpLambdaIntegration('RecordIntegration', recordApi);
    const uploadIntegration = new HttpLambdaIntegration('UploadIntegration', uploadApi);
    const assessmentIntegration = new HttpLambdaIntegration(
      'AssessmentIntegration',
      assessmentApi,
    );

    httpApi.addRoutes({
      path: '/me',
      methods: [apigwv2.HttpMethod.GET, apigwv2.HttpMethod.PUT],
      integration: recordIntegration,
    });
    httpApi.addRoutes({
      path: '/goals',
      methods: [apigwv2.HttpMethod.GET, apigwv2.HttpMethod.PUT],
      integration: recordIntegration,
    });
    httpApi.addRoutes({
      path: '/days',
      methods: [apigwv2.HttpMethod.GET],
      integration: recordIntegration,
    });
    httpApi.addRoutes({
      path: '/days/{date}',
      methods: [apigwv2.HttpMethod.GET],
      integration: recordIntegration,
    });
    httpApi.addRoutes({
      path: '/days/{date}/nutrition',
      methods: [apigwv2.HttpMethod.POST],
      integration: recordIntegration,
    });
    httpApi.addRoutes({
      path: '/days/{date}/activity',
      methods: [apigwv2.HttpMethod.POST],
      integration: recordIntegration,
    });
    httpApi.addRoutes({
      path: '/nutrition/{entryId}',
      methods: [apigwv2.HttpMethod.PATCH, apigwv2.HttpMethod.DELETE],
      integration: recordIntegration,
    });
    httpApi.addRoutes({
      path: '/activity/{entryId}',
      methods: [apigwv2.HttpMethod.PATCH, apigwv2.HttpMethod.DELETE],
      integration: recordIntegration,
    });
    httpApi.addRoutes({
      path: '/uploads',
      methods: [apigwv2.HttpMethod.POST],
      integration: uploadIntegration,
    });
    httpApi.addRoutes({
      path: '/extractions/{id}',
      methods: [apigwv2.HttpMethod.GET],
      integration: uploadIntegration,
    });
    httpApi.addRoutes({
      path: '/extractions/{id}/confirm',
      methods: [apigwv2.HttpMethod.POST],
      integration: uploadIntegration,
    });
    httpApi.addRoutes({
      path: '/days/{date}/recalculate',
      methods: [apigwv2.HttpMethod.POST],
      integration: assessmentIntegration,
    });
    httpApi.addRoutes({
      path: '/health',
      methods: [apigwv2.HttpMethod.GET],
      integration: recordIntegration,
    });

    const distribution = new cloudfront.Distribution(this, 'Distribution', {
      defaultBehavior: {
        origin: origins.S3BucketOrigin.withOriginAccessControl(websiteBucket),
        viewerProtocolPolicy: cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
        cachePolicy: cloudfront.CachePolicy.CACHING_OPTIMIZED,
      },
      defaultRootObject: 'index.html',
      errorResponses: [
        {
          httpStatus: 403,
          responseHttpStatus: 200,
          responsePagePath: '/index.html',
          ttl: cdk.Duration.minutes(1),
        },
        {
          httpStatus: 404,
          responseHttpStatus: 200,
          responsePagePath: '/index.html',
          ttl: cdk.Duration.minutes(1),
        },
      ],
      minimumProtocolVersion: cloudfront.SecurityPolicyProtocol.TLS_V1_2_2021,
      comment: `Nutrition Tracker ${environmentName}`,
    });

    new budgets.CfnBudget(this, 'MonthlyBudget', {
      budget: {
        budgetName: `nutrition-tracker-${environmentName}`,
        budgetType: 'COST',
        timeUnit: 'MONTHLY',
        budgetLimit: { amount: 20, unit: 'USD' },
      },
    });

    new cdk.CfnOutput(this, 'WebsiteBucketName', { value: websiteBucket.bucketName });
    new cdk.CfnOutput(this, 'UploadBucketName', { value: uploadBucket.bucketName });
    new cdk.CfnOutput(this, 'TableName', { value: table.tableName });
    new cdk.CfnOutput(this, 'ApiUrl', { value: httpApi.apiEndpoint });
    new cdk.CfnOutput(this, 'CloudFrontUrl', {
      value: `https://${distribution.distributionDomainName}`,
    });
    new cdk.CfnOutput(this, 'CloudFrontDistributionId', {
      value: distribution.distributionId,
    });
    new cdk.CfnOutput(this, 'FrontendHint', {
      value: `Build frontend with VITE_API_BASE_URL=${httpApi.apiEndpoint} then sync dist/ to ${websiteBucket.bucketName} and invalidate CloudFront`,
    });

    // Keep shared path referenced so refactor tooling notices the dependency.
    void sharedRoot;
  }
}
