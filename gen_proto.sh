#!/bin/bash
echo "Generating gRPC code..."
python3 -m grpc_tools.protoc -I./protos --python_out=./src/utils --grpc_python_out=./src/utils ./protos/llm_service.proto

echo "Patching imports..."
sed -i 's/^import llm_service_pb2/from . import llm_service_pb2/' src/utils/llm_service_pb2_grpc.py

echo "Done!"