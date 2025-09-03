# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Install dependencies
RUN pip install fastapi uvicorn "uvicorn[standard]" python-dotenv ollama

# Copy the API script into the container
COPY api_router.py .

# Expose the port the API will run on
EXPOSE 1017

# Command to run the API server
CMD ["uvicorn", "api_router:app", "--host", "0.0.0.0", "--port", "1017"]
