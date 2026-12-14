FROM busybox:1.36

COPY index.html /www/index.html
COPY health /www/health

USER 65534:65534

EXPOSE 8080

CMD ["busybox", "httpd", "-f", "-p", "8080", "-h", "/www"]

