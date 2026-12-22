---
doc_id: sop_it_webhook_v1
doc_type: sop
title: 消息推送 Webhook 重试规则
category: IT 运维
version: v1
effective_date: 2026-06-10
source_refs:
  - "参照：阿里云事件总线 EventBridge 事件推送与失败重试机制"
---

# 消息推送 Webhook 重试规则

## 1. 适用范围
适用于订单/售后/物流消息通过 Webhook 推送到商家自建系统的失败重试。

## 2. 推送要求
### 2.1 接收端须在 3 秒内返回 2xx；超时或非 2xx 视为推送失败。
### 2.2 推送消息带签名头（X-Evosop-Signature），接收端应验签。

## 3. 重试策略
### 3.1 失败消息进入重试队列，按先进先出顺序重试。
### 3.2 Webhook 推送失败后按固定间隔 5 分钟重试，最多重试 5 次后丢弃该消息。

## 4. 补偿
重试耗尽丢弃的消息可通过开放平台“消息补偿”接口按时间窗拉取。
