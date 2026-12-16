import json
import pika
import logging
import time

from app.config import settings
from app.services.ml_pipeline import InvalidDepartureDateError, UnknownRouteError
from app.services.online_training import handle_message

logger = logging.getLogger(__name__)

QUEUE = "fare.observations"


class BrokerUnavailable(Exception):
    pass


def publish(payload: dict) -> None:
    if not settings.rabbitmq_url:
        raise BrokerUnavailable("RabbitMQ URL is empty.")
    params = pika.URLParameters(settings.rabbitmq_url)
    params.socket_timeout = 2
    params.blocked_connection_timeout = 2
    params.connection_attempts = 1
    params.retry_delay = 0
    try:
        connection = pika.BlockingConnection(params)
    except Exception as exc:
        raise BrokerUnavailable(str(exc)) from exc
    try:
        channel = connection.channel()
        channel.queue_declare(queue=QUEUE, durable=True)
        channel.basic_publish(
            exchange="",
            routing_key=QUEUE,
            body=json.dumps(payload),
            properties=pika.BasicProperties(content_type="application/json", delivery_mode=2),
        )
    finally:
        connection.close()


def serve() -> None:
    while True:
        try:
            _consume()
        except Exception:
            logger.warning("Fare training queue is unavailable, retrying in 5 seconds.")
            time.sleep(5)


def _consume() -> None:
    params = pika.URLParameters(settings.rabbitmq_url)
    params.heartbeat = 60
    connection = pika.BlockingConnection(params)
    channel = connection.channel()
    channel.queue_declare(queue=QUEUE, durable=True)
    channel.basic_qos(prefetch_count=1)

    def _on_message(ch, method, _properties, body) -> None:
        try:
            result = handle_message(json.loads(body))
            logger.info("Fare queue handled a message: %s", result)
        except (InvalidDepartureDateError, UnknownRouteError, ValueError, KeyError, json.JSONDecodeError):
            logger.exception("Fare queue message is invalid and will not be retried.")
            ch.basic_ack(delivery_tag=method.delivery_tag)
            return
        except Exception:
            logger.exception("Fare queue message was not applied.")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
            return
        ch.basic_ack(delivery_tag=method.delivery_tag)

    channel.basic_consume(queue=QUEUE, on_message_callback=_on_message)
    logger.info("Listening for fare observations on %s", QUEUE)
    channel.start_consuming()
