
FROM python:3.10-slim

# Install Pipenv to manage dependencies
RUN pip install pipenv

# Create a directory for our app
WORKDIR /app

COPY ["Pipfile", "Pipfile.lock", "./"]

#  Install dependencies directly into the system (no virtual env needed inside Docker)
RUN pipenv install --system --deploy

COPY ["predict.py", "spam-model.bin", "./"]


EXPOSE 9696

ENTRYPOINT ["gunicorn", "--bind", "0.0.0.0:9696", "predict:app"]
