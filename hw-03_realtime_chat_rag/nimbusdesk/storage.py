from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateSchema

from nimbusdesk.models import Base

engine = create_engine("postgresql+psycopg://", connect_args={"connect_timeout": 3}, pool_pre_ping=True)
Session = sessionmaker(engine)


def initialize():
    with engine.begin() as connection:
        connection.execute(CreateSchema("domain", if_not_exists=True))
        Base.metadata.create_all(connection)
