"""Registration, login and logout using Django's user accounts."""

from django.contrib.auth import authenticate, get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.core.validators import validate_email
from django.db import IntegrityError
from rest_framework import status
from rest_framework.authtoken.models import Token
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

User = get_user_model()


def read_text(data, key, limit):
    value = data.get(key) if isinstance(data, dict) else None
    return value[:limit] if isinstance(value, str) else ""


def user_data(user):
    return {"name": user.first_name, "email": user.email}


def fail(message, code=status.HTTP_400_BAD_REQUEST):
    return Response({"success": False, "error": message}, status=code)


def logged_in(user, code=status.HTTP_200_OK):
    token, _ = Token.objects.get_or_create(user=user)
    return Response(
        {"success": True, "token": token.key, "user": user_data(user)},
        status=code,
    )


class PublicAuthView(APIView):
    permission_classes = [AllowAny]
    authentication_classes = []
    # Slows down password guessing.
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth"


class RegisterView(PublicAuthView):

    def post(self, request):
        name = read_text(request.data, "name", 150).strip()
        email = read_text(request.data, "email", 150).strip().lower()
        password = read_text(request.data, "password", 128)

        try:
            validate_email(email)
        except ValidationError:
            return fail("Enter a valid email address.")

        if User.objects.filter(username=email).exists():
            return fail("An account with this email already exists.")

        user = User(username=email, email=email, first_name=name)

        try:
            validate_password(password, user)
        except ValidationError as error:
            return fail(" ".join(error.messages))

        user.set_password(password)

        try:
            user.save()
        except IntegrityError:
            return fail("An account with this email already exists.")

        return logged_in(user, status.HTTP_201_CREATED)


class LoginView(PublicAuthView):

    def post(self, request):
        user = authenticate(
            request,
            username=read_text(request.data, "email", 150).strip().lower(),
            password=read_text(request.data, "password", 128),
        )

        if user is None:
            return fail("Wrong email or password.")

        return logged_in(user)


class MeView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        return Response({"success": True, "user": user_data(request.user)})


class LogoutView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        Token.objects.filter(user=request.user).delete()
        return Response({"success": True})