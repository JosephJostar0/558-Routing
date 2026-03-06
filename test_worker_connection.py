import asyncio
import grpc
from src.utils import llm_service_pb2, llm_service_pb2_grpc


async def run():
    # 连接到本地的 Worker
    async with grpc.aio.insecure_channel('localhost:50051') as channel:
        stub = llm_service_pb2_grpc.LLMWorkerStub(channel)

        print("Sending request to Worker...")
        # 构造请求：假设 features[0] 是复杂度 (0.1 = 简单)
        response = await stub.Predict(llm_service_pb2.PredictRequest(  # type: ignore
            request_id="test-001",
            features=[0.1, 0.0, 0.0]
        ))

        print(
            f"Received: Worker={response.worker_id}, Success={response.success}, Latency={response.latency_ms:.2f}ms")

if __name__ == '__main__':
    asyncio.run(run())
