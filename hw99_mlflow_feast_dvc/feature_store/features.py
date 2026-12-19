"""
Определение сущностей и FeatureView для Feast Feature Store.
HW99: Feast Definitions.

Признаки заказа считает выданный common/prepare_fraud_dataset.py (на момент оформления
заказа, без утечек). Таблицу-источник собирает стадия DVC `customer_features`
(feature_store/build_customer_features.py).

В Olist customer_id выдаётся на каждый заказ (уникален в датасете), поэтому по ключу
customer_id в online store лежит ровно feature-frame его заказа.
"""

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String


# 1. Сущность покупателя (customer_id из olist_customers_dataset)
customer_entity = Entity(
    name="customer_id",
    join_keys=["customer_id"],
    value_type=ValueType.STRING,
    description="Идентификатор покупателя в заказе Olist",
)

# 2. Офлайн-источник признаков: Parquet (offline store type: file)
customer_order_source = FileSource(
    name="customer_order_source",
    path="data/customer_features.parquet",
    timestamp_field="event_timestamp",  # = order_purchase_timestamp
    created_timestamp_column="created_timestamp",
)

# 3. FeatureView: все признаки модели (поля common/schemas.py:OrderTransactionInput без id)
customer_order_fv = FeatureView(
    name="customer_order_features",
    entities=[customer_entity],
    ttl=timedelta(days=90),
    schema=[
        Field(name="customer_state", dtype=String, description="Штат покупателя"),
        Field(name="seller_state_first", dtype=String, description="Штат основного продавца"),
        Field(name="is_interstate_order", dtype=Int64, description="1, если штаты покупателя и продавца различаются"),
        Field(name="total_items_count", dtype=Int64, description="Количество позиций в заказе"),
        Field(name="total_products_price", dtype=Float64, description="Суммарная стоимость товаров (BRL)"),
        Field(name="total_freight_value", dtype=Float64, description="Суммарная стоимость доставки (BRL)"),
        Field(name="freight_ratio", dtype=Float64, description="Доставка / стоимость товаров"),
        Field(name="total_payment_value", dtype=Float64, description="Суммарный платёж"),
        Field(name="max_installments", dtype=Int64, description="Максимальное число рассрочек"),
        Field(name="payment_sequential_count", dtype=Int64, description="Количество платежей"),
        Field(name="has_credit_card", dtype=Int64, description="Оплата кредитной картой"),
        Field(name="has_voucher", dtype=Int64, description="Оплата ваучером"),
        Field(name="has_boleto", dtype=Int64, description="Оплата Boleto"),
        Field(name="max_product_weight_g", dtype=Float64, description="Максимальный вес товара, г"),
        Field(name="order_hour", dtype=Int64, description="Час оформления заказа"),
        Field(name="order_dayofweek", dtype=Int64, description="День недели (0 - Пн)"),
    ],
    online=True,
    source=customer_order_source,
    tags={"team": "antifraud", "tier": "tier_1"},
)
