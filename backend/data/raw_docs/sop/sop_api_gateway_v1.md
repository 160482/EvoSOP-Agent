---
doc_id: sop_api_gateway_v1
doc_type: sop
title: 开放平台 API 网关限流规则
category: IT 运维
version: v1
effective_date: 2026-04-20
source_refs:
  - "参照：阿里云云原生 API 网关-路由策略（限流按时间周期请求数控制、重试触发条件：连接失败/后端不可用/指定状态码）"
  - "https://help.aliyun.com/zh/api-gateway/cloud-native-api-gateway/user-guide/routing-policy/"
---

# 开放平台 API 网关限流规则

## 1. 适用范围
适用于商家自研系统/ISV 通过开放平台调用云溯商城 API 的限流管理。

## 2. 限流维度
### 2.1 按应用（app_key）维度限流，不按接口细分（大促预案除外）。

## 3. 常规阈值
### 3.1 读接口与写接口共享应用级配额。

## 4. 限流触发
### 4.1 开放平台单应用限流阈值为 100 QPS，触发限流时返回 429 状态码，响应体不附加额外头信息。
### 4.2 大促期间按预案动态下调，提前 72 小时站内信公告。

## 5. 处理建议
客户端遇到 429 应读取响应头中的限流提示字段并退避重试；持续触发限流的应用可申请配额提升（工单 + 业务说明）。
